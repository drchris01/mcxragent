"""Document and metadata processing for RAG system."""

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import json
import uuid
import shutil


@dataclass
class MedicalCase:
    """Represents a medical case stored in the RAG system.

    Attributes:
        case_id: Unique identifier for the case
        report_text: Full medical report text
        image_path: Path to the stored X-ray image
        embedding_id: Corresponding ID in the FAISS index
        diagnosis: Primary diagnosis for the case
        findings: Dictionary of classification findings (pathology: probability)
        patient_age: Patient age in years
        patient_gender: Patient gender ("M" or "F")
        study_date: Date of the original study
        created_at: Timestamp when case was added to knowledge base
        updated_at: Timestamp when case was last updated
        tags: List of tags for categorization and filtering
    """

    case_id: str
    report_text: str
    image_path: str
    embedding_id: int
    diagnosis: Optional[str] = None
    findings: Optional[Dict[str, float]] = None
    patient_age: Optional[int] = None
    patient_gender: Optional[str] = None
    study_date: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of the case
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MedicalCase":
        """Create instance from dictionary.

        Args:
            data: Dictionary containing case data

        Returns:
            MedicalCase instance
        """
        # Handle missing optional fields with defaults
        defaults = {
            "diagnosis": None,
            "findings": None,
            "patient_age": None,
            "patient_gender": None,
            "study_date": None,
            "tags": [],
        }
        for key, default in defaults.items():
            if key not in data:
                data[key] = default

        return cls(**data)


class MetadataStore:
    """Manages metadata storage for medical cases.

    Uses JSON file for persistence, providing CRUD operations
    for medical case metadata.

    Attributes:
        metadata_path: Path to the JSON file for storing metadata
        cases: Dictionary mapping case_id to MedicalCase
        embedding_id_map: Dictionary mapping embedding_id to case_id
    """

    def __init__(self, metadata_path: Path):
        """Initialize metadata store.

        Args:
            metadata_path: Path to JSON file for storing metadata
        """
        self.metadata_path = Path(metadata_path)
        self.cases: Dict[str, MedicalCase] = {}
        self.embedding_id_map: Dict[int, str] = {}
        self._next_embedding_id: int = 0

        # Load existing data if available
        self.load()

    def generate_case_id(self) -> str:
        """Generate a unique case ID.

        Returns:
            Unique case identifier string
        """
        return f"case_{uuid.uuid4().hex[:12]}"

    def get_next_embedding_id(self) -> int:
        """Get the next available embedding ID.

        Returns:
            Next available integer ID for FAISS index
        """
        current = self._next_embedding_id
        self._next_embedding_id += 1
        return current

    def add_case(
        self,
        report_text: str,
        image_path: str,
        diagnosis: Optional[str] = None,
        findings: Optional[Dict[str, float]] = None,
        patient_age: Optional[int] = None,
        patient_gender: Optional[str] = None,
        study_date: Optional[str] = None,
        tags: Optional[List[str]] = None,
        case_id: Optional[str] = None,
        embedding_id: Optional[int] = None
    ) -> MedicalCase:
        """Add a new medical case to the store.

        Args:
            report_text: Medical report text
            image_path: Path to the X-ray image
            diagnosis: Primary diagnosis
            findings: Classification findings dictionary
            patient_age: Patient age
            patient_gender: Patient gender
            study_date: Date of study
            tags: List of tags
            case_id: Optional specific case ID (auto-generated if None)
            embedding_id: Optional specific embedding ID (auto-assigned if None)

        Returns:
            The created MedicalCase instance
        """
        if case_id is None:
            case_id = self.generate_case_id()

        if embedding_id is None:
            embedding_id = self.get_next_embedding_id()

        case = MedicalCase(
            case_id=case_id,
            report_text=report_text,
            image_path=image_path,
            embedding_id=embedding_id,
            diagnosis=diagnosis,
            findings=findings,
            patient_age=patient_age,
            patient_gender=patient_gender,
            study_date=study_date,
            tags=tags or []
        )

        self.cases[case_id] = case
        self.embedding_id_map[embedding_id] = case_id

        return case

    def get_case(self, case_id: str) -> Optional[MedicalCase]:
        """Retrieve a case by ID.

        Args:
            case_id: Unique case identifier

        Returns:
            MedicalCase instance or None if not found
        """
        return self.cases.get(case_id)

    def get_case_by_embedding_id(self, embedding_id: int) -> Optional[MedicalCase]:
        """Retrieve a case by its FAISS embedding ID.

        Args:
            embedding_id: FAISS index ID

        Returns:
            MedicalCase instance or None if not found
        """
        case_id = self.embedding_id_map.get(embedding_id)
        if case_id:
            return self.cases.get(case_id)
        return None

    def get_cases_by_ids(self, case_ids: List[str]) -> List[MedicalCase]:
        """Retrieve multiple cases by IDs.

        Args:
            case_ids: List of case identifiers

        Returns:
            List of MedicalCase instances (only found cases)
        """
        return [self.cases[cid] for cid in case_ids if cid in self.cases]

    def update_case(self, case_id: str, updates: Dict[str, Any]) -> bool:
        """Update an existing case.

        Args:
            case_id: Case to update
            updates: Dictionary of fields to update

        Returns:
            True if successful, False if case not found
        """
        case = self.cases.get(case_id)
        if not case:
            return False

        # Update allowed fields
        allowed_fields = {
            "report_text", "image_path", "diagnosis", "findings",
            "patient_age", "patient_gender", "study_date", "tags"
        }

        for key, value in updates.items():
            if key in allowed_fields:
                setattr(case, key, value)

        case.updated_at = datetime.now().isoformat()
        return True

    def delete_case(self, case_id: str) -> Optional[int]:
        """Delete a case from the store.

        Args:
            case_id: Case to delete

        Returns:
            The embedding_id of the deleted case (for FAISS cleanup), or None if not found
        """
        case = self.cases.get(case_id)
        if not case:
            return None

        embedding_id = case.embedding_id

        # Remove from maps
        del self.cases[case_id]
        if embedding_id in self.embedding_id_map:
            del self.embedding_id_map[embedding_id]

        return embedding_id

    def get_all_cases(self) -> List[MedicalCase]:
        """Get all stored cases.

        Returns:
            List of all MedicalCase instances
        """
        return list(self.cases.values())

    def search_by_tags(self, tags: List[str], match_all: bool = False) -> List[MedicalCase]:
        """Search cases by tags.

        Args:
            tags: Tags to search for
            match_all: If True, case must have all tags; if False, any tag matches

        Returns:
            List of matching MedicalCase instances
        """
        results = []
        tags_set = set(tags)

        for case in self.cases.values():
            case_tags = set(case.tags)
            if match_all:
                if tags_set.issubset(case_tags):
                    results.append(case)
            else:
                if tags_set.intersection(case_tags):
                    results.append(case)

        return results

    def search_by_diagnosis(self, diagnosis_query: str) -> List[MedicalCase]:
        """Search cases by diagnosis text (case-insensitive partial match).

        Args:
            diagnosis_query: Text to search in diagnosis field

        Returns:
            List of matching MedicalCase instances
        """
        query_lower = diagnosis_query.lower()
        return [
            case for case in self.cases.values()
            if case.diagnosis and query_lower in case.diagnosis.lower()
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base.

        Returns:
            Dictionary with statistics
        """
        total_cases = len(self.cases)

        # Count cases by gender
        gender_counts = {"M": 0, "F": 0, "Unknown": 0}
        for case in self.cases.values():
            if case.patient_gender == "M":
                gender_counts["M"] += 1
            elif case.patient_gender == "F":
                gender_counts["F"] += 1
            else:
                gender_counts["Unknown"] += 1

        # Collect all tags
        all_tags = []
        for case in self.cases.values():
            all_tags.extend(case.tags)

        unique_tags = list(set(all_tags))

        # Age statistics
        ages = [case.patient_age for case in self.cases.values() if case.patient_age is not None]

        return {
            "total_cases": total_cases,
            "gender_distribution": gender_counts,
            "unique_tags": unique_tags,
            "tag_counts": {tag: all_tags.count(tag) for tag in unique_tags},
            "age_statistics": {
                "min": min(ages) if ages else None,
                "max": max(ages) if ages else None,
                "mean": sum(ages) / len(ages) if ages else None,
            } if ages else None,
        }

    def save(self) -> None:
        """Persist metadata to disk."""
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "total_cases": len(self.cases),
            "next_embedding_id": self._next_embedding_id,
            "cases": {cid: case.to_dict() for cid, case in self.cases.items()},
            "embedding_id_to_case_id": {str(k): v for k, v in self.embedding_id_map.items()},
        }

        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self) -> bool:
        """Load metadata from disk.

        Returns:
            True if loaded successfully, False if no existing file
        """
        if not self.metadata_path.exists():
            return False

        try:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self._next_embedding_id = data.get("next_embedding_id", 0)

            # Load cases
            self.cases = {}
            self.embedding_id_map = {}

            for cid, case_data in data.get("cases", {}).items():
                case = MedicalCase.from_dict(case_data)
                self.cases[cid] = case
                self.embedding_id_map[case.embedding_id] = cid

            return True

        except Exception as e:
            print(f"Error loading metadata: {e}")
            return False

    def export_to_file(self, export_path: Path, include_images: bool = False) -> int:
        """Export cases to a JSON file.

        Args:
            export_path: Path to save the export file
            include_images: If True, embed images as base64 strings

        Returns:
            Number of cases exported
        """
        import base64

        export_data = {
            "export_version": "1.0",
            "exported_at": datetime.now().isoformat(),
            "total_cases": len(self.cases),
            "cases": []
        }

        for case in self.cases.values():
            case_dict = case.to_dict()

            if include_images and Path(case.image_path).exists():
                with open(case.image_path, "rb") as img_file:
                    case_dict["image_base64"] = base64.b64encode(img_file.read()).decode("utf-8")

            export_data["cases"].append(case_dict)

        export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)

        return len(self.cases)

    def import_from_file(
        self,
        import_path: Path,
        images_dir: Optional[Path] = None,
        skip_existing: bool = True
    ) -> int:
        """Import cases from a JSON file.

        Args:
            import_path: Path to the import file
            images_dir: Directory containing images (if not embedded in JSON)
            skip_existing: If True, skip cases with existing case_ids

        Returns:
            Number of cases imported
        """
        import base64

        with open(import_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        imported_count = 0

        for case_data in data.get("cases", []):
            case_id = case_data.get("case_id")

            # Skip existing if requested
            if skip_existing and case_id in self.cases:
                continue

            # Handle image
            image_path = case_data.get("image_path", "")
            if "image_base64" in case_data:
                # Decode and save embedded image
                image_filename = f"{case_id}.png"
                if images_dir:
                    images_dir.mkdir(parents=True, exist_ok=True)
                    image_path = str(images_dir / image_filename)

                    with open(image_path, "wb") as img_file:
                        img_file.write(base64.b64decode(case_data["image_base64"]))

            elif images_dir and image_path:
                # Image path is relative, make it absolute
                full_path = Path(image_path)
                if not full_path.is_absolute():
                    image_path = str(images_dir / full_path.name)

            # Create case
            self.add_case(
                report_text=case_data.get("report_text", ""),
                image_path=image_path,
                diagnosis=case_data.get("diagnosis"),
                findings=case_data.get("findings"),
                patient_age=case_data.get("patient_age"),
                patient_gender=case_data.get("patient_gender"),
                study_date=case_data.get("study_date"),
                tags=case_data.get("tags", []),
                case_id=case_id,
            )
            imported_count += 1

        return imported_count
