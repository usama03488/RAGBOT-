
from pypdf import PdfReader
import os

# 1. Specify the PDF file path
pdf_path = "data/feature_engineering.pdf"

# 2. Check whether the PDF exists
if not os.path.exists(pdf_path):
    raise FileNotFoundError(
        f"PDF file not found: {pdf_path}. "
        "Place your PDF in the project folder."
    )

# 3. Load the PDF
print("Loading PDF...")
reader = PdfReader(pdf_path)

# 4. Identify the number of pages
total_pages = len(reader.pages)

print(f"\nPDF loaded successfully!")
print(f"Total Pages: {total_pages}")

# 5. Extract textual content
extracted_text = ""

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    extracted_text += page_text + "\n"

# 6. Display extracted text sample
print("\nExtracted Text Sample:")
print("-" * 50)

print(extracted_text[:1000])

print("-" * 50)

# 7. Verify extraction
if extracted_text.strip():
    print("\nPDF text extraction successful!")
    print(f"Total extracted characters: {len(extracted_text)}")
else:
    print("\nWarning: No text extracted. The PDF may contain scanned images.")
