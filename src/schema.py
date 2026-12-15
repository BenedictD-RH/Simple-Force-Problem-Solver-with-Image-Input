"""Validated scene description passed to the solvers."""
from typing import Optional
from pydantic import BaseModel, Field


class Body(BaseModel):
    id: str
    bbox: list[int]


class Surface(BaseModel):
    type: str                      # "floor" | "incline" | "ceiling" | "wall"
    angle_deg: float = 0.0
    segment: list[int] = []


class Pulley(BaseModel):
    id: str
    center: list[float]            # [x, y] in image pixels
    radius: float                  # pixels
    kind: str = "unknown"          # "fixed" | "movable" | "unknown" (set during assembly)


class Force(BaseModel):
    label: Optional[str] = None
    label_src: str = "none"        # "ocr" | "recovered(conf)" | "none"
    angle_deg: float               # math convention: 0 = right, 90 = up (snapped if near an axis)
    angle_raw_deg: Optional[float] = None   # measured angle before snapping
    on: Optional[str] = None       # body id
    tail: list[float]
    tip: list[float]


class TextItem(BaseModel):
    text: str
    bbox: list[int]


class Scene(BaseModel):
    scene: str = "unknown"
    bodies: list[Body] = []
    pulleys: list[Pulley] = []
    surfaces: list[Surface] = []
    forces: list[Force] = []
    givens: dict[str, str] = Field(default_factory=dict)
    text: list[TextItem] = []
    ambiguities: list[str] = []
