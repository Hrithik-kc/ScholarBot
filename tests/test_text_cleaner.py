
import pytest

from app.ingestion.text_cleaner import clean_text, clean_pages


# Test 1: Remove extra spaces

def test_remove_extra_spaces():

    result = clean_text("Hello     World")

    assert result == "Hello World"


# Test 2: Normalize multiple newlines

def test_normalize_newlines():

    result = clean_text("Hello\n\n\n\nWorld")

    assert result == "Hello\n\nWorld"


# Test 3: Remove null characters

def test_remove_null_characters():

    result = clean_text("Hello\x00World")

    assert result == "HelloWorld"


# Test 4: Empty input

def test_empty_text():

    result = clean_text("")

    assert result == ""


# Test 5: Clean page metadata without losing it

def test_clean_pages():

    pages = [
        {
            "document_name": "sample.pdf",
            "page_number": 1,
            "text": "Hello     World"
        }
    ]

    result = clean_pages(pages)

    assert result[0]["text"] == "Hello World"
    assert result[0]["document_name"] == "sample.pdf"
    assert result[0]["page_number"] == 1
