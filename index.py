import os
import re
import unicodedata
from difflib import SequenceMatcher
from typing import List, Optional, Dict, Any

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="OnePay Apify Clone (Google Places, Apify-like)")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
REQUEST_TIMEOUT_SEC = int(os.getenv("REQUEST_TIMEOUT_SEC", "20"))
REGION_CODE = (os.getenv("REGION_CODE", "CO") or "CO").strip().upper()
MIN_INTERNAL_CANDIDATES = int(os.getenv("MIN_INTERNAL_CANDIDATES", "5"))
MAX_INTERNAL_CANDIDATES = int(os.getenv("MAX_INTERNAL_CANDIDATES", "10"))
NAME_MATCH_THRESHOLD = float(os.getenv("NAME_MATCH_THRESHOLD", "0.60"))
PLACES_BASE = "https://places.googleapis.com/v1"


class ApifyLikeRequest(BaseModel):
    searchStringsArray: List[str] = Field(default_factory=list)
    locationQuery: Optional[str] = "Colombia"
    maxCrawledPlacesPerSearch: Optional[int] = 1
    language: Optional[str] = "es"
    maxImages: Optional[int] = 0
    maxReviews: Optional[int] = 0


def normalize_phone(phone: Optional[str]) -> Optional[str]:
    if not phone:
        return None
    phone = phone.strip()
    if phone.startswith("+"):
        return "+" + re.sub(r"\D", "", phone[1:])
    return re.sub(r"\D", "", phone)


def normalize_text(value: Optional[str]) -> str:
    if not value:
        return ""
    value = value.strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def city_from_components(address_components: List[Dict[str, Any]]) -> Optional[str]:
    for component in address_components or []:
        if "locality" in component.get("types", []):
            return component.get("longText") or component.get("shortText")
    return None


def component_text(address_components: List[Dict[str, Any]], component_type: str) -> Optional[str]:
    for component in address_components or []:
        if component_type in component.get("types", []):
            return component.get("longText") or component.get("shortText")
    return None


def country_code_from_components(address_components: List[Dict[str, Any]]) -> Optional[str]:
    code = component_text(address_components, "country")
    if not code:
        return None
    code = code.upper()
    if code == "COLOMBIA":
        return "CO"
    return code


def query_to_business_name(query: str) -> str:
    norm = normalize_text(query)
    norm = re.sub(r"\binternet\b", " ", norm)
    norm = re.sub(r"\bcolombia\b", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def append_location_if_missing(query: str, location_query: Optional[str]) -> str:
    if not location_query:
        return query.strip()
    query_norm = normalize_text(query)
    location_norm = normalize_text(location_query)
    if location_norm and location_norm in query_norm:
        return query.strip()
    return f"{query} {location_query}".strip()


def name_match_score(query: str, candidate_title: Optional[str]) -> float:
    query_name = query_to_business_name(query)
    title = normalize_text(candidate_title)
    if not query_name or not title:
        return 0.0

    q_tokens = {tok for tok in query_name.split() if len(tok) > 2}
    t_tokens = {tok for tok in title.split() if len(tok) > 2}
    if not q_tokens or not t_tokens:
        return 0.0

    overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
    similarity = SequenceMatcher(None, query_name, title).ratio()
    return max(overlap, similarity)


def call_search_text(query: str, language: str = "es", page_size: int = 1) -> List[Dict[str, Any]]:
    url = f"{PLACES_BASE}/places:searchText"
    headers = {
        "X-Goog-Api-Key": GOOGLE_API_KEY,
        "Content-Type": "application/json",
        "X-Goog-FieldMask": (
            "places.id,places.displayName,places.formattedAddress,"
            "places.rating,places.userRatingCount,places.primaryTypeDisplayName,"
            "places.googleMapsUri,places.businessStatus,places.location"
        ),
    }
    safe_page_size = max(1, min(int(page_size or 1), MAX_INTERNAL_CANDIDATES))
    body = {
        "textQuery": query,
        "languageCode": language or "es",
        "regionCode": REGION_CODE,
        "rankPreference": "RELEVANCE",
        "pageSize": safe_page_size,
    }

    response = requests.post(url, headers=headers, json=body, timeout=REQUEST_TIMEOUT_SEC)
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Google searchText error: {response.text}")

    return response.json().get("places", []) or []


def call_place_details(place_id: str) -> Dict[str, Any]:
    if not place_id:
        return {}

    url = f"{PLACES_BASE}/places/{place_id}"
    headers = {
        "X-Goog-Api-Key": GOOGLE_API_KEY,
        "X-Goog-FieldMask": (
            "id,displayName,formattedAddress,addressComponents,internationalPhoneNumber,"
            "websiteUri,googleMapsUri,rating,userRatingCount,primaryTypeDisplayName,"
            "businessStatus,location,plusCode"
        ),
    }

    response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SEC)
    if response.status_code >= 400:
        return {}
    return response.json()


def is_in_region(detail: Dict[str, Any], region_code: str = "CO") -> bool:
    region_code = (region_code or "").upper().strip()
    if not region_code:
        return True

    components = detail.get("addressComponents", [])
    cc = country_code_from_components(components)
    if cc:
        return cc == region_code or (region_code == "CO" and cc == "COLOMBIA")

    formatted = normalize_text(detail.get("formattedAddress"))
    return "colombia" in formatted if region_code == "CO" else False


def map_to_apify_shape(
    search_item: Dict[str, Any],
    detail: Dict[str, Any],
    query: str,
    language: str,
    rank: int,
) -> Dict[str, Any]:
    display = detail.get("displayName") or search_item.get("displayName") or {}
    title = display.get("text")
    address = detail.get("formattedAddress") or search_item.get("formattedAddress")
    address_components = detail.get("addressComponents", [])
    location = detail.get("location") or search_item.get("location") or {}

    phone_raw = detail.get("internationalPhoneNumber")
    phone_unformatted = normalize_phone(phone_raw)
    category_obj = detail.get("primaryTypeDisplayName") or search_item.get("primaryTypeDisplayName") or {}
    category_name = category_obj.get("text")
    rating = detail.get("rating", search_item.get("rating"))
    reviews_count = detail.get("userRatingCount", search_item.get("userRatingCount", 0))
    gmaps_url = detail.get("googleMapsUri") or search_item.get("googleMapsUri")
    website = detail.get("websiteUri")
    city = city_from_components(address_components)
    state = component_text(address_components, "administrative_area_level_1")
    postal_code = component_text(address_components, "postal_code")
    country_code = country_code_from_components(address_components) or REGION_CODE
    street = address.split(",")[0].strip() if address else None

    business_status = detail.get("businessStatus") or search_item.get("businessStatus") or ""
    permanently_closed = business_status == "CLOSED_PERMANENTLY"

    return {
        "title": title,
        "price": None,
        "categoryName": category_name,
        "address": address,
        "neighborhood": None,
        "street": street,
        "city": city,
        "postalCode": postal_code,
        "state": state,
        "countryCode": country_code,
        "website": website,
        "phone": phone_raw,
        "phoneUnformatted": phone_unformatted,
        "claimThisBusiness": False,
        "location": {
            "lat": location.get("latitude"),
            "lng": location.get("longitude"),
        },
        "plusCode": (detail.get("plusCode") or {}).get("globalCode"),
        "totalScore": rating,
        "permanentlyClosed": permanently_closed,
        "temporarilyClosed": False,
        "placeId": search_item.get("id"),
        "categories": [category_name] if category_name else [],
        "fid": None,
        "cid": None,
        "reviewsCount": reviews_count or 0,
        "reviewsDistribution": {},
        "imagesCount": 0,
        "imageCategories": [],
        "scrapedAt": None,
        "googleFoodUrl": None,
        "hotelAds": [],
        "openingHours": [],
        "openingHoursBusinessConfirmationText": None,
        "peopleAlsoSearch": [],
        "placesTags": [],
        "reviewsTags": [],
        "additionalInfo": {},
        "gasPrices": [],
        "url": gmaps_url,
        "searchPageUrl": None,
        "searchString": query,
        "language": language or "es",
        "rank": rank,
        "isAdvertisement": False,
        "imageUrl": None,
        "kgmid": None,
    }


def empty_item() -> Dict[str, Any]:
    return {
        "title": None,
        "totalScore": None,
        "reviewsCount": 0,
        "phoneUnformatted": None,
        "phone": None,
        "address": None,
        "city": None,
        "categoryName": None,
        "website": None,
        "url": None,
        "permanentlyClosed": False,
    }


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "onepay-apify-clone-apify-like",
        "requires": ["GOOGLE_API_KEY"],
    }


@app.post("/v2/acts/compass~crawler-google-places/run-sync-get-dataset-items")
def run_sync_get_dataset_items(payload: ApifyLikeRequest):
    if not GOOGLE_API_KEY:
        raise HTTPException(status_code=500, detail="Missing GOOGLE_API_KEY")

    query = payload.searchStringsArray[0] if payload.searchStringsArray else None
    if not query:
        return [empty_item()]

    query = append_location_if_missing(query, payload.locationQuery)

    requested_candidates = payload.maxCrawledPlacesPerSearch or 1
    page_size = max(requested_candidates, MIN_INTERNAL_CANDIDATES)
    page_size = max(1, min(page_size, MAX_INTERNAL_CANDIDATES))

    candidates = call_search_text(query=query, language=payload.language or "es", page_size=page_size)
    if not candidates:
        return [empty_item()]

    first_in_region: Optional[Dict[str, Any]] = None
    first_in_region_detail: Optional[Dict[str, Any]] = None
    first_in_region_rank = 1

    for i, candidate in enumerate(candidates):
        detail = call_place_details(candidate.get("id", ""))
        if not detail or not is_in_region(detail, REGION_CODE):
            continue

        rank = i + 1
        if first_in_region is None:
            first_in_region = candidate
            first_in_region_detail = detail
            first_in_region_rank = rank

        title = (detail.get("displayName") or candidate.get("displayName") or {}).get("text")
        if name_match_score(query, title) >= NAME_MATCH_THRESHOLD:
            return [map_to_apify_shape(candidate, detail, query, payload.language or "es", rank=rank)]

    if first_in_region and first_in_region_detail:
        return [
            map_to_apify_shape(
                first_in_region,
                first_in_region_detail,
                query,
                payload.language or "es",
                rank=first_in_region_rank,
            )
        ]

    return [empty_item()]
