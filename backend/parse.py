"""Turn raw CV text into structured data with Claude on Amazon Bedrock."""

import os
from typing import Optional

from anthropic import AnthropicBedrock
from pydantic import BaseModel

REGION = os.environ.get("AWS_REGION", "eu-west-1")
MODEL = os.environ.get("CV_PARSER_MODEL", "eu.anthropic.claude-opus-5-5")

# bedrock-runtime endpoint; "eu." profile keeps inference in EU regions
client = AnthropicBedrock(aws_region=REGION)


class Experience(BaseModel):
    company: str
    title: str
    start_date: Optional[str]  # as written on the CV, e.g. "Jan 2022"
    end_date: Optional[str]  # "Present" if current
    summary: Optional[str]


class Education(BaseModel):
    institution: str
    qualification: Optional[str]
    field_of_study: Optional[str]
    start_date: Optional[str]
    end_date: Optional[str]
    grade: Optional[str]


class CV(BaseModel):
    full_name: Optional[str]
    email: Optional[str]
    phone: Optional[str]
    location: Optional[str]
    linkedin: Optional[str]
    github: Optional[str]
    summary: Optional[str]
    skills: list[str]
    languages: list[str]
    experience: list[Experience]
    education: list[Education]
    certifications: list[str]


SYSTEM = (
    "You extract structured data from CV/resume text produced by OCR. "
    "Only use information present in the text; use null for anything missing "
    "and never invent details. Keep dates as written on the CV. "
    "List experience and education most recent first."
)


def parse_cv(text: str) -> CV:
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": f"<cv>\n{text}\n</cv>"}],
        output_format=CV,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Model declined to parse CV: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("CV output was cut off (max_tokens reached)")
    return response.parsed_output


if __name__ == "__main__":
    import sys

    from extract import extract_text

    bucket = sys.argv[1] if len(sys.argv) > 1 else "luke-cv-parser-uploads-2026"
    key = sys.argv[2] if len(sys.argv) > 2 else "cv.pdf"
    cv = parse_cv(extract_text(bucket, key))
    print(cv.model_dump_json(indent=2))
