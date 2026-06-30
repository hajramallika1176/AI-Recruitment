"""Shared constants and small utility functions for AI-Recruiter."""

import re
from datetime import date

REFERENCE_DATE = date(2026, 6, 29)

SERVICE_COMPANIES = {
    "TCS", "Infosys", "Wipro", "Accenture", "Cognizant",
    "Capgemini", "HCL", "Tech Mahindra", "Mindtree", "Mphasis",
}

PRODUCT_INDUSTRIES = {
    "Software", "AI/ML", "SaaS", "Fintech", "E-commerce", "Food Delivery",
    "EdTech", "HealthTech", "HealthTech AI", "Conversational AI", "AdTech",
    "Transportation", "Gaming", "Insurance Tech", "Internet", "Media",
    "Consumer Electronics", "AI Services", "Voice AI",
}

PREFERRED_CITIES = ("Pune", "Noida", "Gurgaon", "Delhi")
WELCOME_CITIES = (
    "Hyderabad", "Mumbai", "Bangalore", "Bengaluru", "Chennai", "Jaipur",
    "Kolkata", "Ahmedabad", "Chandigarh", "Coimbatore", "Indore", "Kochi",
    "Trivandrum", "Vizag", "Bhubaneswar",
)

YEAR_RE = re.compile(r"(\d{1,2}(?:\.\d)?)\+?\s+years?")


def clamp(value: float, low: float, high: float) -> float:
    """Limit a numeric value to a fixed inclusive range."""
    return max(low, min(high, value))


def parse_iso_date(value):
    """Parse an ISO date safely. Returns None when the value is missing/bad."""
    try:
        return date.fromisoformat(value[:10]) if value else None
    except Exception:
        return None
