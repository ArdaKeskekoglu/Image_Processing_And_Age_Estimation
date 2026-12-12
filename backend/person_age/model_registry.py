"""Singleton kalıbıyla merkezi model yükleme ve önbellek yöneticisi."""

from collections.abc import Callable
from threading import Lock
from typing import Any, Self


class ModelRegistry:
    """Model örneklerini uygulama boyunca tek sefer yükleyip paylaşan Singleton sınıf."""

    # Tekil örnek ve iş parçacığı güvenliği kilidi sınıf düzeyinde tutulur
    _instance: Self | None = None
    _instance_lock: Lock = Lock()

    def __new__(cls) -> Self:
        """Her çağrıda aynı `ModelRegistry` örneğinin dönmesini sağlar."""
        # Çift kontrollü kilitleme ile eşzamanlı isteklerde tek örnek garantilenir
        if cls._instance is None:
            with cls._instance_lock:
                # Kilit alındıktan sonra tekrar kontrol edilir
                if cls._instance is None:
                    instance = super().__new__(cls)
                    # Önbellek sözlüğü ve yükleme kilidi yalnızca ilk oluşturmada kurulur
                    instance._models: dict[str, Any] = {}
                    instance._load_lock: Lock = Lock()
                    cls._instance = instance
        return cls._instance

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        """Anahtar önbellekte varsa döndürür; yoksa `loader` ile bir kez yükler."""
        # Boş anahtar önbellek tutarlılığını bozacağı için reddedilir
        if not key or not key.strip():
            raise ValueError("Model anahtarı boş olamaz.")

        # Hızlı okuma: model zaten bellekteyse kilit beklemeden döndür
        if key in self._models:
            return self._models[key]

        # Aynı modelin aynı anda iki kez yüklenmesini önlemek için kilitle
        with self._load_lock:
            # Beklerken başka bir iş parçacığı yüklediyse tekrar yükleme
            if key not in self._models:
                self._models[key] = loader()
            return self._models[key]

    def has_model(self, key: str) -> bool:
        """Verilen anahtarın önbellekte yüklü olup olmadığını bildirir."""
        # Önbellek sözlüğünde anahtar varlığını kontrol eder
        return key in self._models

    def clear(self) -> None:
        """Önbellekteki tüm modelleri temizler (özellikle test izolasyonu için)."""
        # Temizleme işlemi yükleme kilidi altında güvenli biçimde yapılır
        with self._load_lock:
            self._models.clear()
