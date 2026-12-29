"""Распознавание речи библиотекой TinyASR через её C API."""
import ctypes
import json
import os

LIB_DIR = os.environ.get("TINYASR_DIR", "/opt/tinyasr")
LANGUAGES = ("ru", "en", "uk")
SAMPLE_RATE = 16000
_CHUNK = SAMPLE_RATE * 10
_ERR_LEN = 512


def _load_library():
    """Загружает библиотеку и описывает сигнатуры используемых функций."""
    lib = ctypes.CDLL(os.path.join(LIB_DIR, "libtinyasr.so"))
    ptr, text, size = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
    signatures = {
        "tinyasr_load_file": (ptr, [text, text, text, size]),
        "tinyasr_free": (None, [ptr]),
        "tinyasr_set_threads": (None, [ptr, ctypes.c_uint32]),
        "tinyasr_file_new": (ptr, [ptr, text, ctypes.c_uint32, text, size]),
        "tinyasr_file_push": (None, [ptr, ptr, size]),
        "tinyasr_file_finish": (None, [ptr]),
        "tinyasr_file_next": (text, [ptr]),
        "tinyasr_file_free": (None, [ptr]),
    }
    for name, (restype, argtypes) in signatures.items():
        func = getattr(lib, name)
        func.restype, func.argtypes = restype, argtypes
    return lib


def transcribe(samples, language, threads):
    """Распознаёт моно float32 16 кГц.

    Возвращает генератор фраз; фраза - список слов {"text", "start", "end"}.
    """
    lib = _load_library()
    err = ctypes.create_string_buffer(_ERR_LEN)
    models = lib.tinyasr_load_file(
        os.path.join(LIB_DIR, "en-ru-uk.tzf").encode(),
        os.path.join(LIB_DIR, "silero_vad.onnx").encode(), err, _ERR_LEN)
    if not models:
        raise RuntimeError(f"TinyASR не загрузилась: {err.value.decode()}")
    job = None
    try:
        lib.tinyasr_set_threads(models, threads)
        job = lib.tinyasr_file_new(models, language.encode(), 0, err, _ERR_LEN)
        if not job:
            raise RuntimeError(f"TinyASR: {err.value.decode()}")
        for start in range(0, len(samples), _CHUNK):
            chunk = samples[start:start + _CHUNK]
            lib.tinyasr_file_push(job, chunk.ctypes.data, len(chunk))
            yield from _ready_phrases(lib, job)
        lib.tinyasr_file_finish(job)
        yield from _ready_phrases(lib, job)
    finally:
        if job:
            lib.tinyasr_file_free(job)
        lib.tinyasr_free(models)


def _ready_phrases(lib, job):
    """Отдаёт фразы, которые уже распознаны."""
    while (phrase := lib.tinyasr_file_next(job)) is not None:
        words = json.loads(phrase)
        if words:
            yield words
