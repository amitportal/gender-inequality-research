"""
Decision Power Index (DPI) Calculations

This module implements the core DPI methodology for measuring effective
decision-making power in hierarchical organizations.

The Decision Power Index is defined as:
    DPI = Position Weight (PW) × Decision Transmission Ratio (DTR)

Where:
- Position Weight (PW): Graded importance of position within organization (0-100)
- Decision Transmission Ratio (DTR): Fraction of decisions reaching outcome unchanged (0-1)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, validator


class Gender(str, Enum):
    """Gender categories for analysis."""
    FEMALE = "female"
    MALE = "male"
    TRANSGENDER = "transgender"
    NON_BINARY = "non_binary"
    PREFER_NOT_TO_SAY = "prefer_not_to_say"


class OrganizationType(str, Enum):
    """Types of organizations for position weight calibration."""
    CORPORATE_LARGE = "corporate_large"  # > 1000 employees
    CORPORATE_MEDIUM = "corporate_medium"  # 100-1000 employees
    CORPORATE_SMALL = "corporate_small"  # < 100 employees
    GOVERNMENT_CENTRAL = "government_central"
    GOVERNMENT_STATE = "government_state"
    GOVERNMENT_LOCAL = "government_local"
    PANCHAYAT = "panchayat"
    EDUCATIONAL_UNIVERSITY = "educational_university"
    EDUCATIONAL_COLLEGE = "educational_college"
    EDUCATIONAL_SCHOOL = "educational_school"
    HOUSEHOLD = "household"


class PositionWeight(BaseModel):
    """
    Position Weight (PW) represents the hierarchical importance of a position.
    
    Scale: 0-100 where:
    - 90-100: Top leadership (CEO, Sarpanch, VC, Head of household finances)
    - 70-89: Senior leadership (Director, Deputy, Dean)
    - 50-69: Middle management (Manager, Department Head)
    - 30-49: Junior management (Supervisor, Team Lead)
    - 10-29: Staff with decision authority
    - 1-9: Staff with minimal decision authority
    """
    position_title: str
    weight: float = Field(ge=0, le=100)
    organization_type: OrganizationType
    hierarchical_level: int = Field(ge=1)  # 1 = top level
    description: Optional[str] = None
    
    @validator("weight")
    def validate_weight(cls, v):
        """Ensure weight is within bounds."""
        return max(0, min(100, v))
    
    def normalized(self) -> float:
        """Return weight normalized to 0-1 scale."""
        return self.weight / 100.0


# Default position weight templates by organization type
DEFAULT_POSITION_WEIGHTS: Dict[OrganizationType, Dict[str, float]] = {
    OrganizationType.CORPORATE_LARGE: {
        "CEO": 100,
        "CFO": 95,
        "COO": 95,
        "CTO": 90,
        "Vice President": 80,
        "Director": 70,
        "Senior Manager": 55,
        "Manager": 45,
        "Team Lead": 35,
        "Senior Executive": 25,
        "Executive": 15,
        "Associate": 8,
    },
    OrganizationType.PANCHAYAT: {
        "Sarpanch": 100,
        "Up-Sarpanch": 85,
        "Panch": 60,
        "Secretary": 50,
        "Rozgar Sevak": 30,
    },
    OrganizationType.GOVERNMENT_LOCAL: {
        "Commissioner": 100,
        "Additional Commissioner": 90,
        "Joint Commissioner": 80,
        "Deputy Commissioner": 70,
        "Assistant Commissioner": 60,
        "Superintendent": 45,
        "Inspector": 35,
        "Head Clerk": 25,
        "Clerk": 15,
    },
    OrganizationType.EDUCATIONAL_UNIVERSITY: {
        "Vice Chancellor": 100,
        "Pro-Vice Chancellor": 90,
        "Registrar": 85,
        "Dean": 80,
        "Professor": 65,
        "Associate Professor": 50,
        "Assistant Professor": 40,
        "Lecturer": 30,
    },
    OrganizationType.HOUSEHOLD: {
        "Primary Financial Decision Maker": 100,
        "Secondary Financial Decision Maker": 70,
        "Healthcare Decision Maker": 85,
        "Children's Education Decision Maker": 80,
        "Daily Expenditure Manager": 60,
        "Dependent Adult": 20,
    },
}


class DecisionOutcome(BaseModel):
    """Represents the outcome of a single decision."""
    decision_id: str
    original_intent: str
    final_outcome: str
    transmission_score: float = Field(ge=0, le=1)  # 1 = fully transmitted
    modifying_factors: List[str] = Field(default_factory=list)
    external_factors: float = Field(default=0, ge=0, le=1)  # External influence


class DecisionTransmissionRatio(BaseModel):
    """
    Decision Transmission Ratio (DTR) measures how much of a decision-maker's
    intent reaches the final outcome unchanged.
    
    DTR = (Σ decision_transmission_scores) / n_decisions
    
    Adjusted DTR = DTR × (1 - external_factors_weight)
    """
    decision_maker_id: str
    decisions: List[DecisionOutcome] = Field(default_factory=list)
    time_period: str = "monthly"  # monthly, quarterly, yearly
    
    def calculate_raw_dtr(self) -> float:
        """Calculate raw DTR without adjustment."""
        if not self.decisions:
            return 0.0
        return np.mean([d.transmission_score for d in self.decisions])
    
    def calculate_adjusted_dtr(self) -> float:
        """Calculate DTR adjusted for external factors."""
        if not self.decisions:
            return 0.0
        
        adjusted_scores = []
        for d in self.decisions:
            # Adjust for external factors that affected transmission
            adjusted = d.transmission_score * (1 - d.external_factors)
            adjusted_scores.append(adjusted)
        
        return np.mean(adjusted_scores)
    
    @property
    def dtr(self) -> float:
        """Primary DTR value (adjusted)."""
        return self.calculate_adjusted_dtr()


class DecisionPowerIndex(BaseModel):
    """
    The Decision Power Index (DPI) combines position weight with
    decision transmission to measure effective power.
    
    DPI = PW × DTR
    
    Normalized to 0-1 scale where:
    - 1.0 = Maximum power (highest position, all decisions transmitted)
    - 0.0 = No effective power
    """
    individual_id: str
    gender: Gender
    position: PositionWeight
    transmission_ratio: DecisionTransmissionRatio
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def calculate(self) -> float:
        """Calculate the Decision Power Index."""
        pw_normalized = self.position.normalized()
        dtr = self.transmission_ratio.dtr
        return pw_normalized * dtr
    
    @property
    def dpi(self) -> float:
        """Convenience property for DPI value."""
        return self.calculate()
    
    def detailed_breakdown(self) -> Dict[str, float]:
        """Return detailed breakdown of DPI components."""
        return {
            "position_weight": self.position.weight,
            "position_weight_normalized": self.position.normalized(),
            "dtr_raw": self.transmission_ratio.calculate_raw_dtr(),
            "dtr_adjusted": self.transmission_ratio.dtr,
            "dpi": self.dpi,
            "decisions_count": len(self.transmission_ratio.decisions),
        }


def calculate_dpi(
    position_weight: float,
    decision_outcomes: List[Tuple[float, float]],  # (transmission_score, external_factor)
) -> float:
    """
    Convenience function to calculate DPI from raw values.
    
    Args:
        position_weight: Position weight (0-100)
        decision_outcomes: List of (transmission_score, external_factor) tuples
    
    Returns:
        DPI value (0-1)
    """
    if not decision_outcomes:
        return 0.0
    
    pw_normalized = position_weight / 100.0
    
    adjusted_scores = [
        score * (1 - external)
        for score, external in decision_outcomes
    ]
    dtr = np.mean(adjusted_scores)
    
    return pw_normalized * dtr


def calculate_hierarchical_gap(
    organization_dpis: List[DecisionPowerIndex]
) -> Dict[str, float]:
    """
    Calculate gender power gap across an organization hierarchy.
    
    Returns:
    - hierarchical_gender_power_gap: Σ(Male DPI) - Σ(Female DPI)
    - organizational_gender_equity_score: Σ(Female DPI) / Σ(All DPI)
    - level-wise breakdowns
    """
    if not organization_dpis:
        return {
            "hierarchical_gender_power_gap": 0.0,
            "organizational_gender_equity_score": 0.0,
        }
    
    # Group by gender
    male_dpis = [d.dpi for d in organization_dpis if d.gender == Gender.MALE]
    female_dpis = [d.dpi for d in organization_dpis if d.gender == Gender.FEMALE]
    other_dpis = [d.dpi for d in organization_dpis if d.gender not in (Gender.MALE, Gender.FEMALE)]
    
    male_sum = sum(male_dpis)
    female_sum = sum(female_dpis)
    total_sum = male_sum + female_sum + sum(other_dpis)
    
    # Group by hierarchical level
    level_gaps = {}
    levels = set(d.position.hierarchical_level for d in organization_dpis)
    for level in levels:
        level_dpis = [d for d in organization_dpis if d.position.hierarchical_level == level]
        level_male = sum(d.dpi for d in level_dpis if d.gender == Gender.MALE)
        level_female = sum(d.dpi for d in level_dpis if d.gender == Gender.FEMALE)
        level_gaps[f"level_{level}_gap"] = level_male - level_female
        level_gaps[f"level_{level}_female_share"] = (
            level_female / (level_male + level_female) if (level_male + level_female) > 0 else 0
        )
    
    return {
        "hierarchical_gender_power_gap": male_sum - female_sum,
        "organizational_gender_equity_score": female_sum / total_sum if total_sum > 0 else 0,
        "total_male_dpi": male_sum,
        "total_female_dpi": female_sum,
        "male_count": len(male_dpis),
        "female_count": len(female_dpis),
        **level_gaps,
    }


class PositionWeightCalibrator:
    """
    Calibrates position weights across different organization types
    to ensure cross-domain comparability.
    """
    
    def __init__(self):
        self.reference_weights = DEFAULT_POSITION_WEIGHTS.copy()
    
    def get_weight(
        self,
        position_title: str,
        org_type: OrganizationType,
        custom_weight: Optional[float] = None
    ) -> float:
        """
        Get calibrated position weight.
        
        Args:
            position_title: Title of the position
            org_type: Type of organization
            custom_weight: Override with custom weight if provided
        
        Returns:
            Position weight (0-100)
        """
        if custom_weight is not None:
            return custom_weight
        
        org_weights = self.reference_weights.get(org_type, {})
        
        # Try exact match
        if position_title in org_weights:
            return org_weights[position_title]
        
        # Try fuzzy match
        title_lower = position_title.lower()
        for ref_title, weight in org_weights.items():
            if ref_title.lower() in title_lower or title_lower in ref_title.lower():
                return weight
        
        # Default to mid-range weight
        return 50.0
    
    def add_custom_weights(
        self,
        org_type: OrganizationType,
        weights: Dict[str, float]
    ) -> None:
        """Add custom position weights for an organization type."""
        if org_type not in self.reference_weights:
            self.reference_weights[org_type] = {}
        self.reference_weights[org_type].update(weights)


# Global calibrator instance
position_calibrator = PositionWeightCalibrator()
