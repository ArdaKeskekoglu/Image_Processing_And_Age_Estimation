"""Yüz–kişi eşleştirme ve yüz filtresi için white-box testleri (US-06)."""

import pytest

from backend.person_age.detectors.face_detector import filter_and_clip_faces
from backend.person_age.geometry import box_area, containment_ratio
from backend.person_age.matcher import match_faces_to_persons
from backend.person_age.schemas import AgeStatus, FaceDetection, PersonDetection


def test_match_single_and_partial_visible_persons() -> None:
    """Yüzü görünen kişi eşleşir; arkası dönük kişi UNAVAILABLE kalır."""
    persons = [
        # Birinci kişinin üst bölgesinde yüz kutusu mevcut
        PersonDetection(bbox=(20.0, 20.0, 140.0, 320.0), detection_score=0.92),
        # İkinci kişi arkası dönük olduğu için yüz tespit edilmez
        PersonDetection(bbox=(200.0, 20.0, 320.0, 320.0), detection_score=0.88),
    ]
    # Yalnızca birinci kişiye ait görünür yüz kutusu tanımlanır
    faces = [FaceDetection(bbox=(55.0, 35.0, 105.0, 95.0), confidence=0.95)]

    # Geometrik eşleştirme çalıştırılır
    matches = match_faces_to_persons(persons=persons, faces=faces)

    # Birinci kişi eşleşmeli, yüzsüz ikinci kişi UNAVAILABLE kalmalıdır
    assert len(matches) == 2
    assert matches[0].status == AgeStatus.OK
    assert matches[0].face is not None
    assert matches[1].status == AgeStatus.UNAVAILABLE
    assert matches[1].face is None


def test_match_ignores_background_face_and_low_containment() -> None:
    """Kişi kutusunun dışında kalan veya kapsama oranı düşük yüzler eşleştirilmez."""
    # Tek bir hedef kişi kutusu oluşturulur
    persons = [PersonDetection(bbox=(100.0, 50.0, 200.0, 300.0), detection_score=0.90)]
    faces = [
        # Kişi kutusunun tamamen dışındaki arka plan yüzü
        FaceDetection(bbox=(10.0, 10.0, 45.0, 50.0), confidence=0.94),
        # Yalnızca küçük bir kenarı kişi kutusuna giren düşük kapsamalı yüz
        FaceDetection(bbox=(60.0, 60.0, 110.0, 110.0), confidence=0.91),
    ]

    # Minimum %50 kapsama şartı uygulanır
    matches = match_faces_to_persons(persons=persons, faces=faces, min_containment=0.50)

    # Kapsama şartı sağlanmadığı için kişi yüzsüz kabul edilir
    assert matches[0].status == AgeStatus.UNAVAILABLE
    assert matches[0].face is None


def test_match_marks_overlapping_ambiguous_persons_as_uncertain() -> None:
    """İki çakışan kişi kutusuna eşit derecede uyan yüz belirsiz (UNCERTAIN) sayılır."""
    persons = [
        # İki neredeyse özdeş kişi kutusu aynı yüzü kapsıyor
        PersonDetection(bbox=(50.0, 20.0, 190.0, 300.0), detection_score=0.89),
        PersonDetection(bbox=(54.0, 20.0, 194.0, 300.0), detection_score=0.87),
    ]
    # İki kutunun ortasında duran tek yüz tanımlanır
    faces = [FaceDetection(bbox=(95.0, 40.0, 145.0, 100.0), confidence=0.96)]

    # Belirsizlik marjı içindeki farklarda eşleştirme iptal edilir
    matches = match_faces_to_persons(
        persons=persons,
        faces=faces,
        min_containment=0.50,
        ambiguity_margin=0.10,
    )

    # Yanlış kişiye yaş yazmamak için iki aday da belirsiz işaretlenir
    assert matches[0].status == AgeStatus.UNCERTAIN
    assert matches[0].face is None
    assert matches[1].status == AgeStatus.UNCERTAIN
    assert matches[1].face is None


def test_match_handles_empty_faces_list() -> None:
    """Hiç yüz bulunmadığında tüm kişiler için UNAVAILABLE sonucu üretilir."""
    # Yüz dedektörü boş liste döndürdüğünde tüm kişiler yüzsüz işaretlenir
    persons = [
        PersonDetection(bbox=(10.0, 10.0, 90.0, 200.0), detection_score=0.85),
        PersonDetection(bbox=(120.0, 10.0, 200.0, 200.0), detection_score=0.82),
    ]

    matches = match_faces_to_persons(persons=persons, faces=[])

    # Her iki kişi için de yaş tahmini atlanacaktır
    assert [item.status for item in matches] == [AgeStatus.UNAVAILABLE, AgeStatus.UNAVAILABLE]


def test_filter_and_clip_faces_enforces_thresholds_and_bounds() -> None:
    """Yüz filtresi düşük güvenli ve minik yüzleri eler, taşanları kırpar."""
    raw_faces = [
        # Eşik altında elenmelidir
        FaceDetection(bbox=(20.0, 20.0, 60.0, 60.0), confidence=0.40),
        # Görüntü dışından taşan kısım kırpılmalıdır
        FaceDetection(bbox=(-5.0, 10.0, 45.0, 60.0), confidence=0.92),
        # Minimum 8 piksel altında kalan gürültü elenmelidir
        FaceDetection(bbox=(100.0, 100.0, 105.0, 105.0), confidence=0.95),
    ]

    # Sadece eşiği aşan ve kırpılabilen yüz kalmalıdır
    filtered = filter_and_clip_faces(
        detections=raw_faces,
        image_width=320,
        image_height=240,
        confidence_threshold=0.50,
        min_box_size_px=8.0,
    )

    assert len(filtered) == 1
    assert filtered[0].bbox == (0.0, 10.0, 45.0, 60.0)

    # Geçersiz görüntü boyutu ve geometri yardımcıları doğrulanır
    with pytest.raises(ValueError):
        filter_and_clip_faces(raw_faces, image_width=0, image_height=240, confidence_threshold=0.5)
    # Alan ve kesişmeyen kutu oranları doğrulanır
    assert box_area((10.0, 10.0, 30.0, 40.0)) == 600.0
    assert containment_ratio((10.0, 10.0, 20.0, 20.0), (50.0, 50.0, 60.0, 60.0)) == 0.0
