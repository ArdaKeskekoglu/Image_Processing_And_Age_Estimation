"""Yüz kutuları ile kişi kutularını geometrik olarak eşleştiren modül."""

from dataclasses import dataclass

from backend.person_age.geometry import containment_ratio, is_center_inside
from backend.person_age.schemas import AgeStatus, FaceDetection, PersonDetection


@dataclass(frozen=True)
class FaceMatchResult:
    """Her kişi kutusu için eşleştirme sonucunu ve durumunu tutar."""

    person_index: int
    face: FaceDetection | None
    status: AgeStatus


def _compute_candidate_score(face: FaceDetection, person: PersonDetection) -> float:
    """Kapsama oranı ve yüzün kişi kutusundaki dikey konumuna göre uyum puanı üretir."""
    # Yüz alanının ne kadarının kişi kutusu içinde kaldığı hesaplanır
    containment = containment_ratio(face.bbox, person.bbox)
    person_height = max(1.0, person.bbox[3] - person.bbox[1])
    face_cy = (face.bbox[1] + face.bbox[3]) / 2.0

    # Yüzler genelde kişi kutusunun üst bölümünde olduğu için üst yarıya hafif öncelik verilir
    relative_y = max(0.0, min(1.0, (face_cy - person.bbox[1]) / person_height))
    upper_body_score = 1.0 - relative_y
    # Ağırlıklı birleşim ile yanlış alt-gövde eşleşmeleri azaltılır
    return 0.75 * containment + 0.25 * upper_body_score


def match_faces_to_persons(
    persons: list[PersonDetection],
    faces: list[FaceDetection],
    min_containment: float = 0.50,
    ambiguity_margin: float = 0.10,
) -> list[FaceMatchResult]:
    """Yüzleri bire-bir kişi kutularıyla eşleştirir; belirsiz durumları ayırır."""
    # Yüz yoksa her kişi için yaş tahmini atlanacak şekilde UNAVAILABLE döner
    if not faces:
        return [
            FaceMatchResult(person_index=idx, face=None, status=AgeStatus.UNAVAILABLE)
            for idx in range(len(persons))
        ]

    # Her yüz için uygun kişi adaylarını ve uyum puanlarını topla
    ambiguous_persons: set[int] = set()
    scored_pairs: list[tuple[float, float, int, int]] = []

    for f_idx, face in enumerate(faces):
        candidates: list[tuple[float, int]] = []
        for p_idx, person in enumerate(persons):
            # Yüz merkezi kişi kutusu dışında veya kapsama oranı düşükse aday yapma
            if not is_center_inside(face.bbox, person.bbox):
                continue
            ratio = containment_ratio(face.bbox, person.bbox)
            if ratio < min_containment:
                continue
            # Geçerli aday çifti skorlanarak listeye eklenir
            candidates.append((_compute_candidate_score(face, person), p_idx))

        # Hiçbir kişiyle örtüşmeyen arka plan yüzleri yok sayılır
        if not candidates:
            continue

        # Aynı yüz iki kişi kutusuna neredeyse eşit uyuyorsa belirsiz işaretle
        candidates.sort(key=lambda item: item[0], reverse=True)
        if len(candidates) >= 2 and (candidates[0][0] - candidates[1][0]) < ambiguity_margin:
            # Her iki kişi için de yanlış yaş tahminini önlemek adına belirsiz kaydı tutulur
            ambiguous_persons.add(candidates[0][1])
            ambiguous_persons.add(candidates[1][1])
            continue

        # Net adaylar bire-bir atama havuzuna eklenir
        for score, p_idx in candidates:
            scored_pairs.append((score, face.confidence, p_idx, f_idx))

    # En yüksek puanlı çiftten başlayarak bire-bir eşleştirme yap
    scored_pairs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    assigned_faces: dict[int, FaceDetection] = {}
    used_face_indices: set[int] = set()

    for _, _, p_idx, f_idx in scored_pairs:
        # Belirsiz kişiler veya daha önce atanmış yüz/kişiler tekrar eşleştirilmez
        if p_idx in ambiguous_persons or p_idx in assigned_faces or f_idx in used_face_indices:
            continue
        assigned_faces[p_idx] = faces[f_idx]
        used_face_indices.add(f_idx)

    # Kişi sırasını bozmadan sonuç listesini oluştur
    results: list[FaceMatchResult] = []
    for p_idx in range(len(persons)):
        if p_idx in assigned_faces:
            # Başarılı eşleşmede yaş aşaması çalıştırılabilir
            results.append(
                FaceMatchResult(person_index=p_idx, face=assigned_faces[p_idx], status=AgeStatus.OK)
            )
        elif p_idx in ambiguous_persons:
            # Belirsiz eşleşmede yanlış yaş vermemek için tahmin yapılmaz
            results.append(
                FaceMatchResult(person_index=p_idx, face=None, status=AgeStatus.UNCERTAIN)
            )
        else:
            # Yüzü görünmeyen kişi sayılır ancak yaşı boş kalır
            results.append(
                FaceMatchResult(person_index=p_idx, face=None, status=AgeStatus.UNAVAILABLE)
            )
    return results
