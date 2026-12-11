"""Kutu kırpma, alan ve kapsama oranı için ortak geometri yardımcıları."""

from backend.person_age.schemas import BoundingBox


def box_area(bbox: BoundingBox) -> float:
    """Verilen `[x1, y1, x2, y2]` kutusunun piksel alanını hesaplar."""
    # Geçersiz veya ters kutularda negatif alan oluşmasını engeller
    width = max(0.0, bbox[2] - bbox[0])
    height = max(0.0, bbox[3] - bbox[1])
    return width * height


def clip_box_to_image(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> BoundingBox | None:
    """Kutu koordinatlarını orijinal görüntü sınırları içine kırpar."""
    x1, y1, x2, y2 = bbox

    # Görüntü dışına taşan koordinatları [0, genişlik/yükseklik] aralığına çek
    cx1 = max(0.0, min(float(x1), float(image_width)))
    cy1 = max(0.0, min(float(y1), float(image_height)))
    cx2 = max(0.0, min(float(x2), float(image_width)))
    cy2 = max(0.0, min(float(y2), float(image_height)))

    # Kırpma sonrası alan sıfıra indiyse kutu geçersiz kabul edilir
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    # UI ve API okunabilirliği için koordinatlar iki ondalık basamağa yuvarlanır
    return (round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2))


def intersection_area(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """İki dikdörtgen kutunun kesişim alanını döndürür."""
    # Kesişim dikdörtgeninin sol-üst ve sağ-alt köşeleri belirlenir
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    # Kutu çifti kesişmiyorsa alan 0.0 döner
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def containment_ratio(inner_box: BoundingBox, outer_box: BoundingBox) -> float:
    """İç kutunun (yüz) dış kutu (kişi) içinde kalma oranını [0, 1] döner."""
    inner_area = box_area(inner_box)
    # Sıfır alanlı kutularda sıfıra bölme hatası önlenir
    if inner_area <= 0.0:
        return 0.0
    return intersection_area(inner_box, outer_box) / inner_area


def is_center_inside(inner_box: BoundingBox, outer_box: BoundingBox) -> bool:
    """İç kutunun ağırlık merkezinin dış kutu sınırlarında olup olmadığını kontrol eder."""
    # Yüz merkezi hesaplanarak taşan kutuların yanlış eşleşmesi azaltılır
    cx = (inner_box[0] + inner_box[2]) / 2.0
    cy = (inner_box[1] + inner_box[3]) / 2.0
    return outer_box[0] <= cx <= outer_box[2] and outer_box[1] <= cy <= outer_box[3]


def compute_scaled_size(
    orig_width: int,
    orig_height: int,
    max_side: int | None,
) -> tuple[int, int]:
    """En-boy oranını koruyarak çıkarım için çalışma boyutunu hesaplar."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError("Görüntü boyutları pozitif olmalıdır.")

    # Ölçekleme kapalıysa veya görüntü zaten sınır içindeyse orijinal boyut döner
    longest_side = max(orig_width, orig_height)
    if max_side is None or longest_side <= max_side:
        return (orig_width, orig_height)

    # En uzun kenar `max_side` olacak şekilde oran korunarak küçültülür
    ratio = max_side / float(longest_side)
    scaled_w = max(1, round(orig_width * ratio))
    scaled_h = max(1, round(orig_height * ratio))
    return (scaled_w, scaled_h)


def scale_box_to_original(
    bbox: BoundingBox,
    scale_x: float,
    scale_y: float,
    orig_width: int,
    orig_height: int,
) -> BoundingBox | None:
    """Ölçeklenmiş görüntüdeki kutuyu orijinal piksel uzayına geri dönüştürür."""
    # Küçültülmüş koordinatlar ölçek katsayılarıyla çarpılıp sınır içine kırpılır
    projected = (
        bbox[0] * scale_x,
        bbox[1] * scale_y,
        bbox[2] * scale_x,
        bbox[3] * scale_y,
    )
    return clip_box_to_image(projected, orig_width, orig_height)
