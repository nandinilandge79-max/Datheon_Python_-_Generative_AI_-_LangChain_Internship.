"""
Pydantic models for Invoice data extraction and validation.
"""

from typing import Optional
from pydantic import BaseModel, Field, validator


class PartyInfo(BaseModel):
    """Represents seller or buyer details on an invoice."""

    name: str = Field(..., min_length=1, description="Organization or individual name")
    address: Optional[str] = Field(default=None, description="Mailing or billing address")
    email: Optional[str] = Field(default=None, description="Contact email address if listed")
    tax_id: Optional[str] = Field(default=None, description="GSTIN, VAT, or Tax ID if listed")

    @validator("name")
    def validate_name(cls, value: str) -> str:
        """Ensure party name is not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Party name cannot be empty.")
        return cleaned


class InvoiceData(BaseModel):
    """Validated structured representation of an extracted invoice."""

    invoice_number: str = Field(..., min_length=1, description="Unique invoice identifier")
    invoice_date: str = Field(..., min_length=1, description="Date the invoice was issued")
    seller: PartyInfo = Field(..., description="Seller or vendor information")
    buyer: PartyInfo = Field(..., description="Buyer or customer information")
    total_amount: float = Field(..., gt=0.0, description="Total payable invoice amount")
    tax_amount: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Tax amount included in or applied to the invoice",
    )
    currency: str = Field(..., min_length=3, max_length=10, description="Currency code (e.g., INR, USD, EUR)")
    extraction_mode: Optional[str] = Field(
        default=None,
        description="Extraction source indicator ('gemini_api' or 'demo_fallback')",
    )

    @validator("invoice_number", "invoice_date")
    def validate_non_empty_string(cls, value: str) -> str:
        """Ensure required string fields are non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @validator("currency")
    def normalize_currency(cls, value: str) -> str:
        """Normalize currency code to uppercase."""
        cleaned = value.strip().upper()
        if len(cleaned) < 3:
            raise ValueError("Currency code must be at least 3 characters (e.g., USD, INR).")
        return cleaned

    @validator("tax_amount")
    def validate_tax_within_total(cls, value: Optional[float], values: dict) -> Optional[float]:
        """Ensure tax_amount does not exceed total_amount when both are present."""
        if value is not None and "total_amount" in values:
            if value > values["total_amount"]:
                raise ValueError("tax_amount cannot be greater than total_amount.")
        return value
