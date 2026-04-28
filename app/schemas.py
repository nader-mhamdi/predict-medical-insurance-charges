from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    age: int = Field(..., gt=0, description="Customer age in years")
    sex: Literal["female", "male"] = Field(..., description="Biological sex")
    bmi: float = Field(..., gt=0, description="Body mass index")
    children: int = Field(..., ge=0, description="Number of dependent children")
    smoker: Literal["no", "yes"] = Field(..., description="Smoking status")
    region: Literal["northeast", "northwest", "southeast", "southwest"] = Field(
        ...,
        description="US region",
    )

    @field_validator("sex", "smoker", "region", mode="before")
    @classmethod
    def normalize_categorical_text(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class PredictionResponse(BaseModel):
    predicted_charges: float = Field(..., description="Estimated medical insurance cost")
    currency: str = Field(default="USD", description="Currency for predicted charges")
    model_version: str = Field(default="v1", description="Model version identifier")
