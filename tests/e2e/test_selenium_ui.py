"""Real-browser Selenium E2E (UI / Black-Box) tests for K1 flows: T01–T04, T09, responsive UI (P5-K1).

Per docs/05-test-ve-kalite.md: Selenium tests serve as UI/black-box verification
in addition to pytest white-box unit tests (never replacing white-box tests).
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from PIL import Image, PngImagePlugin
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from backend.app.config import AppSettings
from backend.app.main import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_live_server(app) -> tuple[str, uvicorn.Server, threading.Thread]:
    port = _find_free_port()
    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=0.5)
            if resp.status_code == 200:
                return base_url, server, thread
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    server.should_exit = True
    raise RuntimeError("Local test uvicorn server failed to start within 10s.")


def _stop_live_server(server: uvicorn.Server, thread: threading.Thread) -> None:
    server.should_exit = True
    thread.join(timeout=5.0)


@pytest.fixture(scope="module")
def live_server_url() -> Iterator[str]:
    url, server, thread = _start_live_server(create_app())
    try:
        yield url
    finally:
        _stop_live_server(server, thread)


@pytest.fixture(scope="module")
def tight_limit_server_url() -> Iterator[str]:
    tight_app = create_app(settings=AppSettings(max_file_size_mb=1 / 1024))
    url, server, thread = _start_live_server(tight_app)
    try:
        yield url
    finally:
        _stop_live_server(server, thread)


@pytest.fixture(scope="module")
def browser() -> Iterator[webdriver.Remote]:
    driver = None
    chrome_err: Exception | None = None

    try:
        chrome_opts = ChromeOptions()
        chrome_opts.add_argument("--headless=new")
        chrome_opts.add_argument("--no-sandbox")
        chrome_opts.add_argument("--disable-dev-shm-usage")
        chrome_opts.add_argument("--window-size=1280,900")
        chrome_opts.page_load_strategy = "eager"
        driver = webdriver.Chrome(options=chrome_opts)
    except Exception as exc:
        chrome_err = exc
        edge_opts = EdgeOptions()
        edge_opts.add_argument("--headless=new")
        edge_opts.add_argument("--no-sandbox")
        edge_opts.add_argument("--disable-dev-shm-usage")
        edge_opts.add_argument("--window-size=1280,900")
        edge_opts.page_load_strategy = "eager"
        try:
            driver = webdriver.Edge(options=edge_opts)
        except Exception as edge_exc:
            pytest.fail(
                f"Neither Chrome nor Edge WebDriver could start: Chrome={chrome_err!r}, Edge={edge_exc!r}"
            )

    try:
        yield driver
    finally:
        driver.quit()


def _wait_visible(driver: webdriver.Remote, element_id: str, timeout: float = 45.0):
    return WebDriverWait(driver, timeout).until(
        EC.visibility_of_element_located((By.ID, element_id))
    )


def _upload_and_analyze(driver: webdriver.Remote, file_path: Path) -> None:
    file_input = driver.find_element(By.ID, "fileInput")
    file_input.send_keys(str(file_path.resolve()))
    WebDriverWait(driver, 8.0).until(
        lambda d: d.find_element(By.ID, "analyzeBtn").is_enabled()
    )
    analyze_btn = driver.find_element(By.ID, "analyzeBtn")
    driver.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'});", analyze_btn)
    analyze_btn.click()


def test_e2e_health_module_bar_and_disclaimers(
    browser: webdriver.Remote, live_server_url: str
) -> None:
    browser.set_window_size(1280, 900)
    browser.get(live_server_url)

    WebDriverWait(browser, 10.0).until(
        lambda d: "ok" in d.find_element(By.ID, "healthBadge").text.lower()
    )
    page_text = browser.find_element(By.TAG_NAME, "body").text.lower()
    assert "kesin gerçeklik" in page_text
    assert "diske kaydedilmez" in page_text

    # Open System Status screen (#/sistem) and verify all 5 module cards are visibly rendered
    system_link = browser.find_element(By.CSS_SELECTOR, '.side-nav-item[data-nav="system"]')
    system_link.click()
    _wait_visible(browser, "systemSection")
    chips = WebDriverWait(browser, 10.0).until(
        lambda d: d.find_elements(By.CSS_SELECTOR, "#moduleStatusBar .module-chip")
    )
    assert len(chips) == 5
    assert all(chip.is_displayed() for chip in chips)


def test_e2e_t01_jpeg_upload_preview_and_results(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    jpeg_path = tmp_path / "e2e_t01.jpg"
    Image.new("RGB", (160, 120), color=(45, 95, 165)).save(jpeg_path, format="JPEG")

    browser.set_window_size(1280, 900)
    browser.get(live_server_url)

    file_input = browser.find_element(By.ID, "fileInput")
    file_input.send_keys(str(jpeg_path.resolve()))
    WebDriverWait(browser, 8.0).until(lambda d: d.find_element(By.ID, "previewImage").is_displayed())
    assert browser.find_element(By.ID, "previewImage").is_displayed()

    analyze_btn = browser.find_element(By.ID, "analyzeBtn")
    browser.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'});", analyze_btn)
    analyze_btn.click()

    _wait_visible(browser, "reportSection")
    assert "JPEG" in browser.find_element(By.ID, "analysisMetaBadge").text
    assert "JPEG" in browser.find_element(By.ID, "rawJsonOutput").get_attribute("textContent")

    # Open AI Models detail screen and confirm independent AI cards are directly visible
    ai_row = browser.find_element(By.CSS_SELECTOR, '.category-row[data-category="ai"]')
    ai_row.click()
    _wait_visible(browser, "detailSection")
    ai_cards = WebDriverWait(browser, 10.0).until(
        lambda d: d.find_elements(By.CSS_SELECTOR, "#aiModelsContainer .ai-model-card")
    )
    assert len(ai_cards) >= 2
    assert all(card.is_displayed() for card in ai_cards)

    # Switch to Classical detail tab and confirm algorithm name is visible
    browser.find_element(By.CSS_SELECTOR, '.detail-tab[data-detail-tab="forgery"]').click()
    WebDriverWait(browser, 8.0).until(
        lambda d: d.find_element(By.ID, "classicalMeta").is_displayed()
    )
    assert "SIFT" in browser.find_element(By.ID, "classicalMeta").text


def test_e2e_t02_animated_gif_shows_first_frame_notice_and_results(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    gif_path = tmp_path / "e2e_t02_anim.gif"
    frames = [
        Image.new("RGB", (96, 72), color=(20, 80, 140)),
        Image.new("RGB", (96, 72), color=(180, 80, 40)),
    ]
    frames[0].save(gif_path, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)

    browser.get(live_server_url)
    browser.find_element(By.ID, "fileInput").send_keys(str(gif_path.resolve()))
    gif_notice = _wait_visible(browser, "gifNotice")
    assert "ilk kare" in gif_notice.text.lower()

    browser.find_element(By.ID, "analyzeBtn").click()
    _wait_visible(browser, "reportSection")
    warnings_section = _wait_visible(browser, "warningsSection")
    assert "ilk kare" in warnings_section.text.lower()


def test_e2e_t03_fake_jpeg_displays_400_error_banner(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    fake_jpg = tmp_path / "e2e_t03_fake.jpg"
    fake_jpg.write_bytes(b"plain text pretending to be a jpeg")

    browser.get(live_server_url)
    _upload_and_analyze(browser, fake_jpg)

    err_banner = _wait_visible(browser, "errorBanner")
    assert "INVALID_IMAGE" in err_banner.text
    assert "d-none" in browser.find_element(By.ID, "reportSection").get_attribute("class")


def test_e2e_fake_txt_renamed_to_png_displays_forensic_reason(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    fake_png = tmp_path / "sahte_metin.png"
    fake_png.write_text("Bu dosya aslinda bir TXT metin dosyasidir.", encoding="utf-8")

    browser.get(live_server_url)
    _upload_and_analyze(browser, fake_png)

    err_banner = _wait_visible(browser, "errorBanner")
    err_detail = _wait_visible(browser, "errorDetail")
    text = err_banner.text
    assert "INVALID_IMAGE" in text
    assert "sahte görüntü" in text.lower()
    assert "düz metin (txt)" in text.lower()
    assert "89 50 4E 47" in err_detail.text
    assert "d-none" in browser.find_element(By.ID, "reportSection").get_attribute("class")


def test_e2e_t04_oversized_file_displays_413_error_banner(
    browser: webdriver.Remote, tight_limit_server_url: str, tmp_path: Path
) -> None:
    large_file = tmp_path / "e2e_t04_overlimit.png"
    large_file.write_bytes(b"\x89PNG" + (b"A" * 3072))

    browser.get(tight_limit_server_url)
    _upload_and_analyze(browser, large_file)

    err_banner = _wait_visible(browser, "errorBanner")
    assert "FILE_TOO_LARGE" in err_banner.text


def test_e2e_t09_metadata_found_not_found_and_unreadable_in_ui(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    # 1. AI-tagged PNG -> report -> metadata detail
    tagged_path = tmp_path / "e2e_t09_tagged.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "Stable Diffusion WebUI")
    Image.new("RGB", (80, 80), color=(90, 90, 90)).save(tagged_path, format="PNG", pnginfo=pnginfo)

    browser.get(live_server_url)
    _upload_and_analyze(browser, tagged_path)
    _wait_visible(browser, "reportSection")
    browser.find_element(By.CSS_SELECTOR, '.category-row[data-category="metadata"]').click()
    _wait_visible(browser, "detailSection")
    assert "AI etiketi bulundu" in browser.find_element(By.ID, "metadataTagState").text
    assert len(browser.find_elements(By.CSS_SELECTOR, "#metadataFindingsBody .metadata-ai-row")) >= 1

    # 2. Clean untagged JPEG
    clean_path = tmp_path / "e2e_t09_clean.jpg"
    Image.new("RGB", (80, 80), color=(90, 90, 90)).save(clean_path, format="JPEG")
    browser.find_element(By.CSS_SELECTOR, '.side-nav-item[data-nav="home"]').click()
    _wait_visible(browser, "uploadSection")
    _upload_and_analyze(browser, clean_path)
    _wait_visible(browser, "reportSection")
    browser.find_element(By.CSS_SELECTOR, '.category-row[data-category="metadata"]').click()
    _wait_visible(browser, "detailSection")
    WebDriverWait(browser, 10.0).until(
        lambda d: "Etiket bulunamadı" in d.find_element(By.ID, "metadataTagState").text
    )

    # 3. Corrupted XMP PNG (unreadable metadata, detail screen still renders)
    broken_xmp_path = tmp_path / "e2e_t09_unreadable.png"
    bad_info = PngImagePlugin.PngInfo()
    bad_info.add_text("XML:com.adobe.xmp", "<x:xmpmeta><broken></x:xmpmeta>")
    Image.new("RGB", (80, 80), color=(90, 90, 90)).save(broken_xmp_path, format="PNG", pnginfo=bad_info)
    browser.find_element(By.CSS_SELECTOR, '.side-nav-item[data-nav="home"]').click()
    _wait_visible(browser, "uploadSection")
    _upload_and_analyze(browser, broken_xmp_path)
    _wait_visible(browser, "reportSection")
    browser.find_element(By.CSS_SELECTOR, '.category-row[data-category="metadata"]').click()
    _wait_visible(browser, "detailSection")
    WebDriverWait(browser, 10.0).until(
        lambda d: "Metadata okunamadı" in d.find_element(By.ID, "metadataTagState").text
    )
    assert browser.find_element(By.ID, "detailSection").is_displayed()


def test_e2e_mobile_responsive_layout_and_clear_reset(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    png_path = tmp_path / "e2e_mobile.png"
    Image.new("RGB", (120, 90), color=(30, 140, 110)).save(png_path, format="PNG")

    browser.set_window_size(375, 812)
    browser.get(live_server_url)
    WebDriverWait(browser, 10.0).until(
        lambda d: "ok" in d.find_element(By.ID, "healthBadge").text.lower()
    )
    _upload_and_analyze(browser, png_path)
    _wait_visible(browser, "reportSection")

    # Verify zero horizontal overflow on mobile viewport in report screen
    overflow = browser.execute_script(
        "return document.documentElement.scrollWidth - document.documentElement.clientWidth;"
    )
    assert overflow <= 2

    # "Yeni fotoğraf" resets cleanly back to Home with report hidden
    new_btn = browser.find_element(By.ID, "newAnalysisBtn")
    browser.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'});", new_btn)
    new_btn.click()

    _wait_visible(browser, "uploadSection")
    assert "d-none" in browser.find_element(By.ID, "reportSection").get_attribute("class")
    assert not browser.find_element(By.ID, "analyzeBtn").is_enabled()


def test_e2e_mirrored_copy_paste_displays_copy_paste_verdict(
    browser: webdriver.Remote, live_server_url: str, tmp_path: Path
) -> None:
    import numpy as np
    from PIL import ImageDraw

    rng = np.random.default_rng(771)
    arr = rng.integers(35, 220, size=(420, 640, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    src_box = (30, 90, 210, 290)
    for idx in range(16):
        px = int(rng.integers(42, 185))
        py = int(rng.integers(102, 265))
        col = tuple(int(c) for c in rng.integers(10, 250, size=3))
        if idx % 2 == 0:
            draw.rectangle((px, py, px + 14, py + 14), fill=col, outline=(255, 255, 255))
        else:
            draw.ellipse((px, py, px + 14, py + 14), fill=col, outline=(0, 0, 0))
    draw.line((40, 270, 195, 105), fill=(250, 20, 20), width=3)
    flipped = img.crop(src_box).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    img.paste(flipped, (410, 100))

    cm_path = tmp_path / "e2e_mirror_copypaste.png"
    img.save(cm_path, format="PNG")

    browser.set_window_size(1280, 900)
    browser.get(live_server_url)
    _upload_and_analyze(browser, cm_path)

    _wait_visible(browser, "reportSection")
    headline = browser.find_element(By.ID, "overallHeadline").text.lower()
    assert "copy-paste" in headline
    pill = browser.find_element(By.ID, "listClassicalPill").text.lower()
    assert "copy-paste" in pill
