"""Extract job listings from HTML or an explicitly requested Selenium session."""

from dataclasses import dataclass
from pathlib import Path
import time
from urllib.parse import quote

from bs4 import BeautifulSoup
import pandas as pd


@dataclass(frozen=True)
class ScraperConfig:
    search_query: str = "برنامه نویس پایتون"
    max_pages: int = 10
    wait_timeout: int = 10
    headless: bool = True
    search_url_template: str = "https://jobinja.ir/jobs?filters[keywords][0]={query}"
    job_card_selector: str = "li.o-listView__item"
    title_selector: str = "a.c-jobListView__titleLink"
    company_selector: str = "li.c-jobListView__metaItem:nth-of-type(1) span"
    location_selector: str = "li.c-jobListView__metaItem:nth-of-type(2) span"
    next_button_selector: str = "a[rel='next']"


def parse_job_cards(html: str, config: ScraperConfig = ScraperConfig()) -> list[dict[str, str]]:
    records = []
    for card in BeautifulSoup(html, "html.parser").select(config.job_card_selector):
        record = {}
        for name, selector in (("title", config.title_selector), ("company", config.company_selector),
                               ("location", config.location_selector)):
            element = card.select_one(selector)
            record[name] = element.get_text(strip=True) if element else "N/A"
        records.append(record)
    return records


def scrape_jobs(config: ScraperConfig) -> list[dict[str, str]]:
    from selenium import webdriver
    from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException, TimeoutException
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as conditions
    from selenium.webdriver.support.ui import WebDriverWait

    if config.max_pages < 1:
        raise ValueError("max_pages must be at least 1")
    options = Options()
    if config.headless:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1920,1080")
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(config.search_url_template.format(query=quote(config.search_query)))
        wait = WebDriverWait(driver, config.wait_timeout)
        records = []
        for page in range(config.max_pages):
            try:
                wait.until(conditions.presence_of_element_located((By.CSS_SELECTOR, config.job_card_selector)))
                records.extend(parse_job_cards(driver.page_source, config))
                if page + 1 == config.max_pages:
                    break
                old_cards = driver.find_elements(By.CSS_SELECTOR, config.job_card_selector)
                if not old_cards:
                    break
                next_button = wait.until(conditions.element_to_be_clickable((By.CSS_SELECTOR, config.next_button_selector)))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", next_button)
                driver.execute_script("arguments[0].click();", next_button)
                wait.until(conditions.staleness_of(old_cards[0]))
                time.sleep(1)
            except (TimeoutException, NoSuchElementException, StaleElementReferenceException):
                break
        return records
    finally:
        driver.quit()


def save_jobs(records: list[dict[str, str]], output: str | Path) -> None:
    pd.DataFrame(records, columns=["title", "company", "location"]).to_csv(output, index=False, encoding="utf-8-sig")
