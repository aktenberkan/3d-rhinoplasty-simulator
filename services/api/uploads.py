import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError


class InputError(ValueError):
    def __init__(self, code, message, status=400):
        self.code, self.message, self.status = code, message, status


async def save_upload(upload, field, directory, max_bytes, min_dimension):
    is_video = field == "video"
    formats = {"image/jpeg": ("JPEG", ".jpg"), "image/png": ("PNG", ".png")}
    if is_video:
        if upload.content_type != "video/mp4":
            raise InputError("unsupported_format", "Video MP4 biçiminde olmalıdır.")
        suffix = ".mp4"
    else:
        if upload.content_type not in formats:
            raise InputError("unsupported_format", "Fotoğraflar JPEG veya PNG olmalıdır.")
        suffix = formats[upload.content_type][1]
    path = Path(directory) / (field + suffix)
    size = 0
    with path.open("xb") as target:
        while True:
            chunk = await upload.read(65536)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise InputError("file_too_large", "Dosya izin verilen boyutu aşıyor.", 413)
            target.write(chunk)
    if not size:
        raise InputError("empty_file", "Boş dosya yüklenemez.")
    if is_video:
        with path.open("rb") as source:
            header = source.read(32)
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise InputError("invalid_video", "Geçerli bir MP4 dosyası yükleyin.")
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    if image.format != formats[upload.content_type][0]:
                        raise InputError("mime_mismatch", "Dosya içeriği bildirilen türle uyuşmuyor.")
                    if min(image.size) < min_dimension or max(image.size) > 8192:
                        raise InputError(
                            "invalid_dimensions", "Fotoğraf boyutları 128–8192 piksel olmalıdır."
                        )
                    image.verify()
                with Image.open(path) as image:
                    image.load()
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            SyntaxError,
            ValueError,
        ) as exc:
            if isinstance(exc, InputError):
                raise
            raise InputError("invalid_image", "Fotoğraf okunamadı; JPEG veya PNG yükleyin.") from None
    return str(path)
