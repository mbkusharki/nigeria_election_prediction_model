"""
Utility helpers for automatic data retrieval and extraction.
"""

import os
import re
import requests
import zipfile
import tempfile


def ensure_internet_connection(test_url='https://www.google.com', timeout=10):
    try:
        requests.get(test_url, timeout=timeout)
        return True
    except requests.RequestException:
        return False


def download_file(url, dest_path, timeout=60):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        return dest_path
    except Exception as e:
        raise ConnectionError(f"Failed to download {url}: {e}")


def download_and_extract_zip(url, extract_to, timeout=60):
    if not ensure_internet_connection():
        raise ConnectionError("No internet connection available for ZIP download.")

    temp_dir = tempfile.mkdtemp()
    temp_zip_path = os.path.join(temp_dir, os.path.basename(url))
    download_file(url, temp_zip_path, timeout=timeout)

    try:
        with zipfile.ZipFile(temp_zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        return extract_to
    except zipfile.BadZipFile as e:
        raise ValueError(f"Failed to extract ZIP file {temp_zip_path}: {e}")


def find_download_links(html, contains=None, suffixes=None):
    if contains is None:
        contains = []
    if suffixes is None:
        suffixes = ['.csv', '.xlsx', '.zip']

    links = re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.IGNORECASE)
    candidates = []
    for link in links:
        normalized = link.strip()
        if any(normalized.lower().endswith(suffix) for suffix in suffixes):
            if all(term.lower() in normalized.lower() for term in contains):
                candidates.append(normalized)
    return candidates
