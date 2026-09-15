"""Compresso - tamamen yerel PDF araçları.

Sıkıştırma motoru ağ bağlantısı, bulut servisi, API anahtarı veya token kullanmaz.
PDF yapısı için pikepdf, görseller için PyMuPDF ve Pillow kullanılır.

Kurulum:
    python -m pip install customtkinter pikepdf pymupdf pillow
"""

from __future__ import annotations

import io
import math
import os
import queue
import shutil
import tempfile
import threading
import time
import webbrowser
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import customtkinter as ctk
import pikepdf
import pymupdf as fitz
from PIL import Image
from tkinter import filedialog, messagebox


@dataclass(frozen=True)
class CompressionPreset:
    label: str
    target_dpi: int | None
    jpeg_quality: int | None
    minimum_saving: float


PRESETS: dict[str, CompressionPreset] = {
    "lossless": CompressionPreset("Lossless · structure only", None, None, 0.00),
    "balanced": CompressionPreset("Balanced · 150 DPI / 78%", 150, 78, 0.06),
    "strong": CompressionPreset("Strong · 110 DPI / 65%", 110, 65, 0.04),
    "maximum": CompressionPreset("Maximum · 85 DPI / 52%", 85, 52, 0.02),
}
PRESET_BY_LABEL = {preset.label: key for key, preset in PRESETS.items()}


@dataclass
class ImageCompressionStats:
    discovered: int = 0
    replaced: int = 0
    skipped: int = 0
    bytes_before: int = 0
    bytes_after: int = 0


@dataclass(frozen=True)
class ImageEncodingTask:
    """Worker'a gönderilen, PDF nesnesi içermeyen salt görsel verisi."""

    xref: int
    original_bytes: bytes
    source_extension: str
    target_width: int
    target_height: int
    jpeg_quality: int


@dataclass(frozen=True)
class ImageEncodingResult:
    """Worker çıktısı; PDF güncellemesi bu sonuçla ana akışta yapılır."""

    xref: int
    original_size: int
    candidate: bytes | None


@dataclass
class CompressionResult:
    original_bytes: int
    output_bytes: int
    image_stats: ImageCompressionStats
    elapsed_seconds: float
    kept_original: bool

    @property
    def saving_percent(self) -> float:
        if not self.original_bytes:
            return 0.0
        return max(0.0, (1 - self.output_bytes / self.original_bytes) * 100)


class CompressionError(RuntimeError):
    """Kullanıcıya gösterilebilen sıkıştırma hatası."""


class LocalPDFCompressor:
    """PDF'leri yalnızca yerel kütüphanelerle güvenli biçimde optimize eder.

    Görsellerin hedef piksel boyutu sabit bir 300 DPI varsayımından değil,
    PDF sayfasında gerçekten kapladıkları alandan hesaplanır. Aynı görsel birden
    fazla yerde kullanılıyorsa en büyük kullanım korunur.
    """

    _MIN_IMAGE_BYTES = 16 * 1024
    _MIN_IMAGE_DIMENSION = 96
    _MAX_WORKERS_CAP = 4

    def __init__(self, max_workers: int | None = None) -> None:
        available_cpus = os.cpu_count() or 2
        default_workers = max(1, min(self._MAX_WORKERS_CAP, available_cpus - 1))
        if max_workers is None:
            self.max_workers = default_workers
        elif max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        else:
            self.max_workers = min(max_workers, self._MAX_WORKERS_CAP)
        # Bellek kullanımını sınırlamak için aynı anda havuzda en fazla iki
        # görev/worker tutulur. PDF belge nesnesi hiçbir göreve gönderilmez.
        self.max_in_flight = max(1, self.max_workers * 2)

    def compress(
        self,
        input_path: str,
        output_path: str,
        preset_key: str,
        new_password: str = "",
        progress: Callable[[float, str], None] | None = None,
    ) -> CompressionResult:
        source = Path(input_path).expanduser().resolve()
        destination = Path(output_path).expanduser().resolve()
        preset = PRESETS.get(preset_key)

        if preset is None:
            raise CompressionError("Unknown compression profile.")
        if not source.is_file():
            raise CompressionError("The selected PDF cannot be found.")
        if source.suffix.lower() != ".pdf":
            raise CompressionError("The selected file is not a PDF.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        original_size = source.stat().st_size
        started = time.perf_counter()
        stats = ImageCompressionStats()
        kept_original = False

        self._notify(progress, 0.02, "Reading PDF...")

        # Çıktıyla aynı diskte geçici dosya oluşturmak atomik os.replace sağlar.
        with tempfile.TemporaryDirectory(
            prefix="compresso_", dir=str(destination.parent)
        ) as temp_dir:
            temp_root = Path(temp_dir)
            current_source = source

            if preset.target_dpi is not None:
                image_stage = temp_root / "images.pdf"
                stats = self._optimize_images(
                    source,
                    image_stage,
                    preset,
                    progress,
                )
                # Hiçbir görsel değişmediyse PyMuPDF ara çıktısını kullanma;
                # böylece gereksiz yeniden yazım ve olası metadata farkları önlenir.
                current_source = image_stage if stats.replaced else source

            final_stage = temp_root / "optimized.pdf"
            self._notify(progress, 0.84, "Optimizing PDF structure...")
            self._optimize_pdf_structure(
                current_source,
                final_stage,
                new_password,
            )

            # Şifresiz işlem dosyayı büyüttüyse orijinali koru. Şifre istendiyse
            # yeni güvenlik ayarlarını kaybetmemek için bu geri dönüş yapılmaz.
            if not new_password and final_stage.stat().st_size >= original_size:
                shutil.copy2(source, final_stage)
                kept_original = True

            self._notify(progress, 0.94, "Validating output...")
            self._validate_pdf(final_stage, new_password)
            output_size = final_stage.stat().st_size
            os.replace(final_stage, destination)

        self._notify(progress, 1.0, "Completed")
        return CompressionResult(
            original_bytes=original_size,
            output_bytes=output_size,
            image_stats=stats,
            elapsed_seconds=time.perf_counter() - started,
            kept_original=kept_original,
        )

    @staticmethod
    def _notify(
        callback: Callable[[float, str], None] | None,
        value: float,
        text: str,
    ) -> None:
        if callback:
            callback(max(0.0, min(1.0, value)), text)

    def _optimize_images(
        self,
        input_path: Path,
        output_path: Path,
        preset: CompressionPreset,
        progress: Callable[[float, str], None] | None,
    ) -> ImageCompressionStats:
        stats = ImageCompressionStats()
        doc = fitz.open(str(input_path))

        try:
            if doc.needs_pass:
                raise CompressionError(
                    "This PDF is encrypted. Unlock it in the Decrypt tab first."
                )

            # xref -> en büyük gerekli piksel boyutu ve nesneyi içeren bir sayfa.
            # Bu tarama ve tüm PDF erişimleri yalnızca bu ana sıkıştırma akışında
            # yapılır; doc/page nesneleri worker havuzuna hiçbir zaman verilmez.
            usage: dict[int, dict[str, int]] = {}
            mask_xrefs: set[int] = set()

            for page_index, page in enumerate(doc):
                seen_on_page: set[int] = set()
                for image_info in page.get_images(full=True):
                    xref, smask = int(image_info[0]), int(image_info[1])
                    if smask > 0:
                        mask_xrefs.add(smask)
                    if xref <= 0 or xref in seen_on_page:
                        continue
                    seen_on_page.add(xref)

                    try:
                        rects = page.get_image_rects(xref, transform=False)
                    except Exception:
                        rects = []
                    if not rects:
                        continue

                    required_w = max(
                        1,
                        max(
                            math.ceil(abs(rect.width) * preset.target_dpi / 72)
                            for rect in rects
                        ),
                    )
                    required_h = max(
                        1,
                        max(
                            math.ceil(abs(rect.height) * preset.target_dpi / 72)
                            for rect in rects
                        ),
                    )
                    # Sayfada 90°/270° döndürülmüş görüntülerde bbox eksenleri
                    # piksel eksenleriyle yer değiştirir. Kare üst sınır kaliteyi
                    # korur; thumbnail yine özgün en-boy oranını muhafaza eder.
                    required_edge = max(required_w, required_h)
                    item = usage.setdefault(
                        xref,
                        {
                            "page": page_index,
                            "width": 0,
                            "height": 0,
                            "smask": smask,
                            "bpc": int(image_info[4]),
                        },
                    )
                    item["width"] = max(item["width"], required_edge)
                    item["height"] = max(item["height"], required_edge)
                    item["smask"] = max(item["smask"], smask)

            stats.discovered = len(usage)
            total = max(1, len(usage))
            completed = 0
            pending: deque[
                tuple[Future[ImageEncodingResult], dict[str, int]]
            ] = deque()

            def report_completed() -> None:
                self._notify(
                    progress,
                    0.08 + (completed / total) * 0.68,
                    f"Optimizing image {completed}/{len(usage)}...",
                )

            def apply_next_result() -> None:
                """Bir worker sonucunu PDF'e yalnızca bu akışta uygula."""
                nonlocal completed
                future, item = pending.popleft()
                try:
                    result = future.result()
                    candidate = result.candidate
                    if candidate is None:
                        stats.skipped += 1
                    else:
                        required_gain = int(
                            result.original_size * (1 - preset.minimum_saving)
                        )
                        if len(candidate) >= required_gain:
                            stats.skipped += 1
                        else:
                            # PDF sözlüğü ve xref güncellemesi worker'da değil,
                            # doc'u açan bu tek akışta gerçekleştirilir.
                            doc[item["page"]].replace_image(
                                result.xref,
                                stream=candidate,
                            )
                            stats.replaced += 1
                            stats.bytes_before += result.original_size
                            stats.bytes_after += len(candidate)
                except Exception:
                    # Tek bir sıra dışı görsel tüm belgeyi başarısız kılmasın.
                    stats.skipped += 1
                completed += 1
                report_completed()

            with ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="compresso-image",
            ) as executor:
                for xref, item in usage.items():
                    # Yumuşak maske/transparanlık ve 1-bit taramalar özel anlam
                    # taşır. Bunları JPEG'e çevirmek görünümü bozabilir.
                    if item["smask"] > 0 or xref in mask_xrefs or item["bpc"] <= 1:
                        stats.skipped += 1
                        completed += 1
                        report_completed()
                        continue

                    try:
                        extracted = doc.extract_image(xref)
                        original_bytes = extracted.get("image", b"")
                        if len(original_bytes) < self._MIN_IMAGE_BYTES:
                            stats.skipped += 1
                            completed += 1
                            report_completed()
                            continue

                        task = ImageEncodingTask(
                            xref=xref,
                            original_bytes=original_bytes,
                            source_extension=str(extracted.get("ext", "")),
                            target_width=item["width"],
                            target_height=item["height"],
                            jpeg_quality=preset.jpeg_quality or 78,
                        )
                        future = executor.submit(_encode_image_task, task)
                        pending.append((future, item))
                    except Exception:
                        stats.skipped += 1
                        completed += 1
                        report_completed()
                        continue

                    # Ham görsel ve aday byte dizilerinin bellekte sınırsız
                    # birikmesini engelleyen kontrollü kayan pencere.
                    if len(pending) >= self.max_in_flight:
                        apply_next_result()

                while pending:
                    apply_next_result()

            doc.save(
                str(output_path),
                garbage=4,
                clean=True,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
                use_objstms=1,
                compression_effort=100,
            )
        finally:
            doc.close()

        return stats

    @classmethod
    def _encode_candidate(
        cls,
        image: Image.Image,
        source_format: str,
        target_width: int,
        target_height: int,
        jpeg_quality: int,
        icc_profile: bytes | None,
    ) -> bytes | None:
        if target_width < 1 or target_height < 1:
            return None

        working = image.copy()
        if working.width > target_width or working.height > target_height:
            working.thumbnail(
                (target_width, target_height),
                Image.Resampling.LANCZOS,
                reducing_gap=3.0,
            )

        jpeg_source = source_format in {"JPG", "JPEG", "JPE"}
        use_jpeg = jpeg_source or cls._looks_photographic(working)
        output = io.BytesIO()

        if use_jpeg:
            if working.mode not in {"RGB", "L", "CMYK"}:
                working = working.convert("RGB")
            save_options: dict[str, object] = {
                "format": "JPEG",
                "quality": jpeg_quality,
                "optimize": True,
                "progressive": False,
            }
            if working.mode == "RGB":
                save_options["subsampling"] = 2
            if icc_profile:
                save_options["icc_profile"] = icc_profile
            working.save(output, **save_options)
        else:
            if working.mode not in {"1", "L", "P", "RGB"}:
                working = working.convert("RGB")
            working.save(output, format="PNG", optimize=True, compress_level=9)

        return output.getvalue()

    @staticmethod
    def _looks_photographic(image: Image.Image) -> bool:
        sample = image.convert("RGB")
        sample.thumbnail((160, 160), Image.Resampling.BILINEAR)
        colors = sample.getcolors(maxcolors=1024)
        return colors is None or len(colors) > 384

    @staticmethod
    def _optimize_pdf_structure(
        input_path: Path,
        output_path: Path,
        new_password: str,
    ) -> None:
        try:
            with pikepdf.Pdf.open(str(input_path)) as pdf:
                pdf.remove_unreferenced_resources()
                save_options: dict[str, object] = {
                    "compress_streams": True,
                    "recompress_flate": True,
                    "object_stream_mode": pikepdf.ObjectStreamMode.generate,
                    "linearize": False,
                }
                if new_password:
                    save_options["encryption"] = pikepdf.Encryption(
                        owner=new_password,
                        user=new_password,
                        R=6,
                        aes=True,
                        metadata=True,
                    )
                pdf.save(str(output_path), **save_options)
        except pikepdf.PasswordError as exc:
            raise CompressionError(
                "This PDF is encrypted. Unlock it in the Decrypt tab first."
            ) from exc

    @staticmethod
    def _validate_pdf(path: Path, secret: str) -> None:
        try:
            if secret:
                with pikepdf.Pdf.open(str(path), **{"password": secret}) as pdf:
                    page_count = len(pdf.pages)
            else:
                with pikepdf.Pdf.open(str(path)) as pdf:
                    page_count = len(pdf.pages)
            if page_count < 1:
                raise CompressionError("The generated PDF contains no pages.")
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError("Output validation failed; no file was replaced.") from exc


def _encode_image_task(task: ImageEncodingTask) -> ImageEncodingResult:
    """Pillow kodlamasını PDF nesnelerinden tamamen bağımsız çalıştırır."""
    with Image.open(io.BytesIO(task.original_bytes)) as opened:
        opened.load()
        image = opened.copy()
        source_format = (opened.format or task.source_extension).upper()
        has_transparency = (
            image.mode in {"RGBA", "LA", "PA"}
            or "transparency" in opened.info
        )
        icc_profile = opened.info.get("icc_profile")

    if has_transparency or min(image.size) < LocalPDFCompressor._MIN_IMAGE_DIMENSION:
        return ImageEncodingResult(
            xref=task.xref,
            original_size=len(task.original_bytes),
            candidate=None,
        )

    candidate = LocalPDFCompressor._encode_candidate(
        image=image,
        source_format=source_format,
        target_width=min(image.width, task.target_width),
        target_height=min(image.height, task.target_height),
        jpeg_quality=task.jpeg_quality,
        icc_profile=icc_profile,
    )
    return ImageEncodingResult(
        xref=task.xref,
        original_size=len(task.original_bytes),
        candidate=candidate,
    )


class PDFMasterApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Compresso - Local PDF Toolkit")
        self.geometry("560x820")
        self.resizable(False, False)
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.compress_file_path: str | None = None
        self.split_file_path: str | None = None
        self.decrypt_file_path: str | None = None
        self.merge_files: list[str] = []
        self.compressor = LocalPDFCompressor()
        self._ui_queue: queue.Queue[
            tuple[Callable[..., None], tuple[object, ...]]
        ] = queue.Queue()

        self.setup_ui()
        # Tk çağrıları yalnızca ana döngüde çalışır. Worker'lar self.after veya
        # widget metotlarını çağırmak yerine bu kuyruğa salt veri bırakır.
        self.after(40, self._drain_ui_queue)

    def _post_to_ui(
        self,
        callback: Callable[..., None],
        *args: object,
    ) -> None:
        """Worker'lardan ana Tk döngüsüne güvenli mesaj aktarımı."""
        self._ui_queue.put((callback, args))

    def _drain_ui_queue(self) -> None:
        """Bekleyen UI olaylarını ana iş parçacığında, sınırlı sayıda işler."""
        processed = 0
        while processed < 64:
            try:
                callback, args = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            callback(*args)
            processed += 1
        self.after(40, self._drain_ui_queue)

    def setup_ui(self) -> None:
        ctk.CTkLabel(
            self,
            text="Your Local PDF Optimization & Security",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(pady=(15, 5))

        self.tabview = ctk.CTkTabview(self, width=500, height=650)
        self.tabview.pack(pady=5, padx=25, fill="both", expand=True)

        self.tab_compress = self.tabview.add("Compress")
        self.tab_merge = self.tabview.add("Merge")
        self.tab_split = self.tabview.add("Split / Extract")
        self.tab_decrypt = self.tabview.add("Decrypt")

        self.setup_compress_tab()
        self.setup_merge_tab()
        self.setup_split_tab()
        self.setup_decrypt_tab()

    def setup_compress_tab(self) -> None:
        self.select_btn = ctk.CTkButton(
            self.tab_compress,
            text="Select PDF File",
            command=self.select_file_compress,
            width=180,
            height=35,
        )
        self.select_btn.pack(pady=(15, 5))

        self.file_label = ctk.CTkLabel(
            self.tab_compress,
            text="No file selected.",
            text_color="gray",
            wraplength=430,
        )
        self.file_label.pack(pady=(0, 12))

        ctk.CTkLabel(
            self.tab_compress,
            text="Compression profile",
            anchor="w",
        ).pack(padx=25, anchor="w")
        self.preset_var = ctk.StringVar(value=PRESETS["balanced"].label)
        self.preset_menu = ctk.CTkOptionMenu(
            self.tab_compress,
            values=[preset.label for preset in PRESETS.values()],
            variable=self.preset_var,
            command=self.update_preset_description,
            width=330,
        )
        self.preset_menu.pack(pady=(5, 5), padx=25, anchor="w")

        self.preset_description = ctk.CTkLabel(
            self.tab_compress,
            text="Good balance for screen viewing and sharing.",
            text_color="gray",
            wraplength=430,
            justify="left",
        )
        self.preset_description.pack(pady=(0, 10), padx=25, anchor="w")

        self.encrypt_var = ctk.BooleanVar(value=False)
        self.encrypt_check = ctk.CTkCheckBox(
            self.tab_compress,
            text="Set New AES-256 Password",
            variable=self.encrypt_var,
            command=self.toggle_password,
        )
        self.encrypt_check.pack(pady=5, padx=25, anchor="w")

        self.password_entry = ctk.CTkEntry(
            self.tab_compress,
            placeholder_text="Enter New Password",
            show="*",
            state="disabled",
            width=330,
        )
        self.password_entry.pack(pady=(0, 10), padx=25, anchor="w")

        self.compress_preview_var = ctk.BooleanVar(value=True)
        self.compress_preview_check = ctk.CTkCheckBox(
            self.tab_compress,
            text="Open in browser after process",
            variable=self.compress_preview_var,
        )
        self.compress_preview_check.pack(pady=(2, 12), padx=25, anchor="w")

        self.compress_progress = ctk.CTkProgressBar(self.tab_compress, width=400)
        self.compress_progress.set(0)
        self.compress_progress.pack(pady=(2, 4))
        self.compress_status = ctk.CTkLabel(
            self.tab_compress,
            text="Ready",
            text_color="gray",
        )
        self.compress_status.pack(pady=(0, 8))

        self.process_btn = ctk.CTkButton(
            self.tab_compress,
            text="Optimize and Save As...",
            command=self.start_compress_thread,
            fg_color="#27ae60",
            hover_color="#2ecc71",
            font=ctk.CTkFont(weight="bold"),
            height=40,
        )
        self.process_btn.pack(pady=(5, 10))

    def update_preset_description(self, selected: str) -> None:
        descriptions = {
            PRESETS["lossless"].label: "No image quality loss; optimizes streams and PDF objects.",
            PRESETS["balanced"].label: "Good balance for screen viewing and sharing.",
            PRESETS["strong"].label: "Smaller output with moderate image quality loss.",
            PRESETS["maximum"].label: "Smallest files; best for previews and email attachments.",
        }
        self.preset_description.configure(text=descriptions.get(selected, ""))

    def setup_merge_tab(self) -> None:
        self.add_merge_btn = ctk.CTkButton(
            self.tab_merge,
            text="Add PDF Files to Merge",
            command=self.select_files_merge,
            width=200,
            height=35,
            fg_color="#2980b9",
            hover_color="#3498db",
        )
        self.add_merge_btn.pack(pady=(15, 5))
        self.merge_list_label = ctk.CTkLabel(
            self.tab_merge,
            text="No files selected for merging.",
            text_color="gray",
            wraplength=430,
        )
        self.merge_list_label.pack(pady=(0, 10))
        self.merge_preview_var = ctk.BooleanVar(value=True)
        self.merge_preview_check = ctk.CTkCheckBox(
            self.tab_merge,
            text="Open in browser after merge",
            variable=self.merge_preview_var,
        )
        self.merge_preview_check.pack(pady=(0, 10), padx=25, anchor="w")
        self.clear_merge_btn = ctk.CTkButton(
            self.tab_merge,
            text="Clear List",
            command=self.clear_merge_list,
            width=120,
            height=28,
            fg_color="#c0392b",
            hover_color="#e74c3c",
        )
        self.clear_merge_btn.pack(pady=(0, 15))
        self.merge_execute_btn = ctk.CTkButton(
            self.tab_merge,
            text="Merge and Save As...",
            command=self.start_merge_thread,
            fg_color="#8e44ad",
            hover_color="#9b59b6",
            font=ctk.CTkFont(weight="bold"),
            height=40,
        )
        self.merge_execute_btn.pack(pady=(10, 15))

    def setup_split_tab(self) -> None:
        self.split_select_btn = ctk.CTkButton(
            self.tab_split,
            text="Select PDF to Split",
            command=self.select_file_split,
            width=180,
            height=35,
            fg_color="#d35400",
            hover_color="#e67e22",
        )
        self.split_select_btn.pack(pady=(15, 5))
        self.split_file_label = ctk.CTkLabel(
            self.tab_split,
            text="No file selected.",
            text_color="gray",
            wraplength=430,
        )
        self.split_file_label.pack(pady=(0, 10))
        self.split_preview_var = ctk.BooleanVar(value=True)
        self.split_preview_check = ctk.CTkCheckBox(
            self.tab_split,
            text="Open in browser after extraction",
            variable=self.split_preview_var,
        )
        self.split_preview_check.pack(pady=(0, 10), padx=25, anchor="w")
        ctk.CTkLabel(
            self.tab_split,
            text="Enter Page Range to Extract (e.g., 1 to 5):",
            text_color="gray",
        ).pack(pady=(0, 5), padx=25, anchor="w")
        range_frame = ctk.CTkFrame(self.tab_split, fg_color="transparent")
        range_frame.pack(pady=5, padx=25, fill="x")
        self.start_page_entry = ctk.CTkEntry(
            range_frame, placeholder_text="Start Page", width=140
        )
        self.start_page_entry.pack(side="left", padx=(0, 10))
        self.end_page_entry = ctk.CTkEntry(
            range_frame, placeholder_text="End Page", width=140
        )
        self.end_page_entry.pack(side="left")
        self.split_execute_btn = ctk.CTkButton(
            self.tab_split,
            text="Extract and Save As...",
            command=self.start_split_thread,
            fg_color="#16a085",
            hover_color="#1abc9c",
            font=ctk.CTkFont(weight="bold"),
            height=40,
        )
        self.split_execute_btn.pack(pady=(20, 15))

    def setup_decrypt_tab(self) -> None:
        self.decrypt_select_btn = ctk.CTkButton(
            self.tab_decrypt,
            text="Select Encrypted PDF",
            command=self.select_file_decrypt,
            width=180,
            height=35,
        )
        self.decrypt_select_btn.pack(pady=(20, 5))
        self.decrypt_file_label = ctk.CTkLabel(
            self.tab_decrypt,
            text="No file selected.",
            text_color="gray",
            wraplength=430,
        )
        self.decrypt_file_label.pack(pady=(0, 10))
        self.decrypt_preview_var = ctk.BooleanVar(value=True)
        self.decrypt_preview_check = ctk.CTkCheckBox(
            self.tab_decrypt,
            text="Open in browser after unlock",
            variable=self.decrypt_preview_var,
        )
        self.decrypt_preview_check.pack(pady=(0, 15), padx=25, anchor="w")
        self.current_password_entry = ctk.CTkEntry(
            self.tab_decrypt,
            placeholder_text="Current PDF Password",
            show="*",
            width=330,
        )
        self.current_password_entry.pack(pady=(5, 20), padx=25)
        self.decrypt_btn = ctk.CTkButton(
            self.tab_decrypt,
            text="Remove Lock and Save As...",
            command=self.process_decrypt,
            fg_color="#c0392b",
            hover_color="#e74c3c",
            font=ctk.CTkFont(weight="bold"),
            height=40,
        )
        self.decrypt_btn.pack(pady=(10, 15))

    def select_file_compress(self) -> None:
        self.compress_file_path = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf")]
        )
        if self.compress_file_path:
            self.file_label.configure(
                text=f"Selected: {os.path.basename(self.compress_file_path)}",
                text_color=("black", "white"),
            )

    def select_file_split(self) -> None:
        self.split_file_path = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf")]
        )
        if self.split_file_path:
            self.split_file_label.configure(
                text=f"Selected: {os.path.basename(self.split_file_path)}",
                text_color=("black", "white"),
            )

    def select_file_decrypt(self) -> None:
        self.decrypt_file_path = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf")]
        )
        if self.decrypt_file_path:
            self.decrypt_file_label.configure(
                text=f"Selected: {os.path.basename(self.decrypt_file_path)}",
                text_color=("black", "white"),
            )

    def select_files_merge(self) -> None:
        files = filedialog.askopenfilenames(filetypes=[("PDF Files", "*.pdf")])
        for file in files:
            if file not in self.merge_files:
                self.merge_files.append(file)
        if files:
            self.merge_list_label.configure(
                text=f"{len(self.merge_files)} files selected for merging.",
                text_color=("black", "white"),
            )

    def clear_merge_list(self) -> None:
        self.merge_files.clear()
        self.merge_list_label.configure(
            text="No files selected for merging.", text_color="gray"
        )

    def toggle_password(self) -> None:
        state = "normal" if self.encrypt_var.get() else "disabled"
        self.password_entry.configure(state=state)
        if state == "normal":
            self.password_entry.focus()
        else:
            self.password_entry.delete(0, "end")

    def start_compress_thread(self) -> None:
        if not self.compress_file_path:
            messagebox.showwarning("Warning", "Please select a PDF file first.")
            return

        output_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            title="Save Optimized PDF As",
            initialfile=f"{Path(self.compress_file_path).stem}_optimized.pdf",
        )
        if not output_path:
            return

        secret = self.password_entry.get() if self.encrypt_var.get() else ""
        if self.encrypt_var.get() and not secret:
            messagebox.showerror(
                "Error", "Password encryption is selected, but no password was entered."
            )
            return

        preset_key = PRESET_BY_LABEL[self.preset_var.get()]
        source_path = self.compress_file_path
        open_preview = self.compress_preview_var.get()
        self.process_btn.configure(state="disabled", text="Processing...")
        self.compress_progress.set(0)

        threading.Thread(
            target=self._compress_worker,
            args=(source_path, output_path, preset_key, secret, open_preview),
            daemon=True,
            name="compresso-compress",
        ).start()

    def _compress_worker(
        self,
        source_path: str,
        output_path: str,
        preset_key: str,
        secret: str,
        open_preview: bool,
    ) -> None:
        try:
            result = self.compressor.compress(
                source_path,
                output_path,
                preset_key,
                secret,
                progress=self._queue_compress_progress,
            )
            self._post_to_ui(
                self._compression_succeeded,
                output_path,
                result,
                open_preview,
            )
        except Exception as exc:
            self._post_to_ui(self._compression_failed, exc)

    def _queue_compress_progress(self, value: float, text: str) -> None:
        self._post_to_ui(self._set_compress_progress, value, text)

    def _set_compress_progress(self, value: float, text: str) -> None:
        self.compress_progress.set(value)
        self.compress_status.configure(text=text)

    def _compression_succeeded(
        self,
        output_path: str,
        result: CompressionResult,
        open_preview: bool,
    ) -> None:
        self.reset_compress_button()
        original_mb = result.original_bytes / (1024 * 1024)
        output_mb = result.output_bytes / (1024 * 1024)
        image_line = (
            f"Images optimized: {result.image_stats.replaced}/"
            f"{result.image_stats.discovered}"
        )
        note = (
            "\nNo smaller safe result was found; the original bytes were preserved."
            if result.kept_original
            else ""
        )
        messagebox.showinfo(
            "Success",
            "Optimization completed!\n\n"
            f"Original: {original_mb:.2f} MB\n"
            f"Optimized: {output_mb:.2f} MB\n"
            f"Saved: {result.saving_percent:.1f}%\n"
            f"{image_line}\n"
            f"Time: {result.elapsed_seconds:.1f} s"
            f"{note}\n\nSaved to:\n{output_path}",
        )
        if open_preview:
            webbrowser.open(Path(output_path).resolve().as_uri())

    def _compression_failed(self, error: Exception) -> None:
        self.reset_compress_button()
        messagebox.showerror("Compression Error", str(error))

    def start_merge_thread(self) -> None:
        if len(self.merge_files) < 2:
            messagebox.showwarning(
                "Warning", "Please select at least 2 PDF files to merge."
            )
            return
        output_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            title="Save Merged PDF As",
            initialfile="merged_document.pdf",
        )
        if not output_path:
            return
        files = tuple(self.merge_files)
        open_preview = self.merge_preview_var.get()
        self.merge_execute_btn.configure(state="disabled", text="Merging...")
        self.add_merge_btn.configure(state="disabled")
        self.clear_merge_btn.configure(state="disabled")
        threading.Thread(
            target=self._merge_worker,
            args=(files, output_path, open_preview),
            daemon=True,
            name="compresso-merge",
        ).start()

    def start_split_thread(self) -> None:
        if not self.split_file_path:
            messagebox.showwarning("Warning", "Please select a PDF file to split.")
            return
        try:
            start_page = int(self.start_page_entry.get().strip())
            end_page = int(self.end_page_entry.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Page numbers must be valid integers.")
            return
        output_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            title="Save Extracted PDF As",
            initialfile=(
                f"{Path(self.split_file_path).stem}_pages_"
                f"{start_page}_to_{end_page}.pdf"
            ),
        )
        if not output_path:
            return
        source_path = self.split_file_path
        open_preview = self.split_preview_var.get()
        self.split_execute_btn.configure(state="disabled", text="Extracting...")
        self.split_select_btn.configure(state="disabled")
        threading.Thread(
            target=self._split_worker,
            args=(source_path, output_path, start_page, end_page, open_preview),
            daemon=True,
            name="compresso-split",
        ).start()

    def _merge_worker(
        self,
        files: tuple[str, ...],
        output_path: str,
        open_preview: bool,
    ) -> None:
        try:
            # Her PDF nesnesi yalnızca bu worker içinde açılır, kullanılır ve
            # kapatılır; UI veya başka worker'larla paylaşılmaz.
            with pikepdf.Pdf.new() as merged_pdf:
                for file in files:
                    with pikepdf.Pdf.open(file) as source:
                        merged_pdf.pages.extend(source.pages)
                merged_pdf.save(
                    output_path,
                    compress_streams=True,
                    object_stream_mode=pikepdf.ObjectStreamMode.generate,
                )
            self._post_to_ui(
                self._merge_succeeded,
                output_path,
                open_preview,
            )
        except Exception as exc:
            self._post_to_ui(self._merge_failed, exc)

    def _merge_succeeded(self, output_path: str, open_preview: bool) -> None:
        self.reset_merge_button()
        messagebox.showinfo(
            "Success", f"PDFs successfully merged!\n\nSaved to:\n{output_path}"
        )
        self.clear_merge_list()
        if open_preview:
            webbrowser.open(Path(output_path).resolve().as_uri())

    def _merge_failed(self, error: Exception) -> None:
        self.reset_merge_button()
        messagebox.showerror("Error", f"An error occurred during merging:\n{error}")

    def _split_worker(
        self,
        source_path: str,
        output_path: str,
        start_page: int,
        end_page: int,
        open_preview: bool,
    ) -> None:
        try:
            # Kaynak ve hedef PDF nesneleri bu worker'ın yerel kapsamındadır.
            with pikepdf.Pdf.open(source_path) as source:
                total_pages = len(source.pages)
                start_index = start_page - 1
                end_index = min(total_pages, end_page)
                if start_page < 1 or start_index >= end_index or start_index >= total_pages:
                    raise CompressionError(
                        f"Invalid page range! This PDF has {total_pages} pages."
                    )
                with pikepdf.Pdf.new() as destination:
                    destination.pages.extend(source.pages[start_index:end_index])
                    destination.save(output_path)
            self._post_to_ui(
                self._split_succeeded,
                output_path,
                open_preview,
            )
        except Exception as exc:
            self._post_to_ui(self._split_failed, exc)

    def _split_succeeded(self, output_path: str, open_preview: bool) -> None:
        self.reset_split_button()
        messagebox.showinfo(
            "Success", f"Pages extracted successfully!\n\nSaved to:\n{output_path}"
        )
        if open_preview:
            webbrowser.open(Path(output_path).resolve().as_uri())

    def _split_failed(self, error: Exception) -> None:
        self.reset_split_button()
        messagebox.showerror("Error", f"An error occurred during splitting:\n{error}")

    def process_decrypt(self) -> None:
        if not self.decrypt_file_path:
            messagebox.showwarning(
                "Warning", "Please select an encrypted PDF file first."
            )
            return
        secret = self.current_password_entry.get()
        if not secret:
            messagebox.showerror(
                "Error", "Please enter the current password of the PDF."
            )
            return
        output_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            title="Save Unlocked PDF As",
            initialfile=f"{Path(self.decrypt_file_path).stem}_unlocked.pdf",
        )
        if not output_path:
            return

        source_path = self.decrypt_file_path
        open_preview = self.decrypt_preview_var.get()
        self.decrypt_btn.configure(state="disabled", text="Unlocking...")
        self.decrypt_select_btn.configure(state="disabled")
        threading.Thread(
            target=self._decrypt_worker,
            args=(source_path, output_path, secret, open_preview),
            daemon=True,
            name="compresso-decrypt",
        ).start()

    def _decrypt_worker(
        self,
        source_path: str,
        output_path: str,
        secret: str,
        open_preview: bool,
    ) -> None:
        try:
            with pikepdf.Pdf.open(source_path, **{"password": secret}) as pdf:
                pdf.save(output_path)
            self._post_to_ui(
                self._decrypt_succeeded,
                output_path,
                open_preview,
            )
        except Exception as exc:
            self._post_to_ui(self._decrypt_failed, exc)

    def _decrypt_succeeded(self, output_path: str, open_preview: bool) -> None:
        self.reset_decrypt_button()
        messagebox.showinfo(
            "Success", f"PDF lock successfully removed!\n\nSaved to:\n{output_path}"
        )
        self.current_password_entry.delete(0, "end")
        if open_preview:
            webbrowser.open(Path(output_path).resolve().as_uri())

    def _decrypt_failed(self, error: Exception) -> None:
        self.reset_decrypt_button()
        if isinstance(error, pikepdf.PasswordError):
            messagebox.showerror(
                "Incorrect Password",
                "The password entered is incorrect or cannot open this file.",
            )
        else:
            messagebox.showerror("Unexpected Error", f"An error occurred:\n{error}")

    def reset_compress_button(self) -> None:
        self.process_btn.configure(state="normal", text="Optimize and Save As...")
        if self.compress_progress.get() < 1:
            self.compress_status.configure(text="Ready")

    def reset_merge_button(self) -> None:
        self.merge_execute_btn.configure(state="normal", text="Merge and Save As...")
        self.add_merge_btn.configure(state="normal")
        self.clear_merge_btn.configure(state="normal")

    def reset_split_button(self) -> None:
        self.split_execute_btn.configure(state="normal", text="Extract and Save As...")
        self.split_select_btn.configure(state="normal")

    def reset_decrypt_button(self) -> None:
        self.decrypt_btn.configure(state="normal", text="Remove Lock and Save As...")
        self.decrypt_select_btn.configure(state="normal")


if __name__ == "__main__":
    app = PDFMasterApp()
    app.mainloop()
