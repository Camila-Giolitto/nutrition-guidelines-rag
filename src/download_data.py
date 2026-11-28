from pathlib import Path
from urllib.request import urlopen

PDF_URL = "https://www.health.gov.au/sites/default/files/australian-dietary-guidelines.pdf"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "australian-dietary-guidelines.pdf"


def download_pdf() -> None:
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)

    if PDF_PATH.exists():
        print(f"PDF already exists: {PDF_PATH}")
        return

    print(f"Downloading PDF to {PDF_PATH}...")

    with urlopen(PDF_URL) as response:
        PDF_PATH.write_bytes(response.read())

    print(f"Download complete: {PDF_PATH}")


if __name__ == "__main__":
    download_pdf()