"""
Pydantic models for Resume data extraction and validation.
"""

import re
from typing import List, Optional
from pydantic import BaseModel, Field, validator


_EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class EducationItem(BaseModel):
    """Represents a single educational qualification."""

    degree: str = Field(..., min_length=1, description="Degree or certification name")
    institution: str = Field(..., min_length=1, description="University, college, or school name")
    graduation_year: Optional[str] = Field(default=None, description="Year of graduation or expected completion")
    gpa: Optional[str] = Field(default=None, description="CGPA, GPA, or percentage if listed")

    @validator("degree", "institution")
    def strip_required_text(cls, value: str) -> str:
        """Ensure required text fields are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class WorkExperienceItem(BaseModel):
    """Represents a single work experience or internship entry."""

    job_title: str = Field(..., min_length=1, description="Role or position title")
    company: str = Field(..., min_length=1, description="Employer or organization name")
    duration: Optional[str] = Field(default=None, description="Employment dates or duration")
    responsibilities: List[str] = Field(
        default_factory=list,
        description="Key responsibilities or achievements",
    )

    @validator("job_title", "company")
    def strip_required_text(cls, value: str) -> str:
        """Ensure job title and company are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class ResumeData(BaseModel):
    """Validated structured representation of an extracted resume."""

    candidate_name: str = Field(..., min_length=1, description="Full name of the candidate")
    email: str = Field(..., description="Primary email address of the candidate")
    phone: Optional[str] = Field(default=None, description="Phone number if available")
    education: List[EducationItem] = Field(
        default_factory=list,
        description="List of educational qualifications",
    )
    technical_skills: List[str] = Field(
        default_factory=list,
        description="List of technical skills, languages, and tools",
    )
    work_experience: List[WorkExperienceItem] = Field(
        default_factory=list,
        description="List of work experience or internship entries",
    )
    experience_years: float = Field(
        ...,
        ge=0.0,
        le=70.0,
        description="Total years of professional or internship experience",
    )
    extraction_mode: Optional[str] = Field(
        default=None,
        description="Extraction source indicator ('gemini_api' or 'demo_fallback')",
    )

    @validator("candidate_name")
    def validate_candidate_name(cls, value: str) -> str:
        """Ensure candidate_name is non-empty after stripping whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("candidate_name cannot be empty.")
        return cleaned

    @validator("email")
    def validate_email_format(cls, value: str) -> str:
        """Validate basic email address format without external dependencies."""
        cleaned = value.strip()
        if not _EMAIL_REGEX.match(cleaned):
            raise ValueError(f"Invalid email address format: '{value}'")
        return cleaned

    @validator("technical_skills", each_item=True)
    def clean_skill_item(cls, value: str) -> str:
        """Strip whitespace from each technical skill."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Technical skill entries cannot be empty.")
        return cleaned
