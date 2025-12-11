import uuid
from pathlib import Path

try:
    import pydicom
except ImportError:
    pydicom = None


def anonymise_filename(original_name: str) -> str:
    """
    Replace original filename with a random UUID while keeping extension.
    """
    ext = Path(original_name).suffix
    return f"{uuid.uuid4().hex}{ext}"


def anonymise_dicom_file(dicom_path: Path, output_path: Path = None) -> Path:
    """
    Very simple DICOM de-identification: removes common patient tags.
    Requires pydicom to be installed.
    """
    if pydicom is None:
        raise ImportError(
            "pydicom is not installed. Run `pip install pydicom` to use this."
        )

    ds = pydicom.dcmread(str(dicom_path))

    # Common identifying tags (extend as needed)
    tags_to_remove = [
        (0x0010, 0x0010),  # PatientName
        (0x0010, 0x0020),  # PatientID
        (0x0010, 0x0030),  # PatientBirthDate
        (0x0010, 0x0040),  # PatientSex
        (0x0008, 0x0090),  # ReferringPhysicianName
    ]

    for tag in tags_to_remove:
        if tag in ds:
            del ds[tag]

    if output_path is None:
        output_path = dicom_path.with_name(
            anonymise_filename(dicom_path.name)
        )

    ds.save_as(str(output_path))
    return output_path
