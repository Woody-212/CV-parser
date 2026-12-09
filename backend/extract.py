import time

import boto3

textract = boto3.client("textract", region_name="eu-west-1")


def extract_text(bucket, key, poll_seconds=1.0, timeout_seconds=120):
    """Return the text of a PDF/image in S3, one line per Textract LINE block.

    Uses the async Textract API so multi-page PDFs work
    (detect_document_text only handles single-page documents).
    """
    job = textract.start_document_text_detection(
        DocumentLocation={"S3Object": {"Bucket": bucket, "Name": key}}
    )
    job_id = job["JobId"]

    deadline = time.monotonic() + timeout_seconds
    while True:
        response = textract.get_document_text_detection(JobId=job_id)
        status = response["JobStatus"]
        if status == "SUCCEEDED":
            break
        if status == "FAILED":
            raise RuntimeError(f"Textract failed: {response.get('StatusMessage')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Textract job {job_id} still {status}")
        time.sleep(poll_seconds)

    lines = []
    while True:
        for block in response["Blocks"]:
            if block["BlockType"] == "LINE":
                lines.append(block["Text"])
        next_token = response.get("NextToken")
        if not next_token:
            break
        response = textract.get_document_text_detection(JobId=job_id, NextToken=next_token)

    return "\n".join(lines)


if __name__ == "__main__":
    print(extract_text("luke-cv-parser-uploads-2026", "cv.pdf"))
