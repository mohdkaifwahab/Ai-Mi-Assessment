
import requests                       
from bs4 import BeautifulSoup          
import pandas as pd                   
import time                           
import re                             


BASE_URL = "https://www.lexaloffle.com"
BBS_URL  = "https://www.lexaloffle.com/bbs/"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/123.0.0.0"
}

target = 100   
delay  = 1.5    


# ============================================================


def get_game_links():
    links = []   
    page  = 1     

    print("Collecting game links...")

    while len(links) < target:

        # cat=7 = Pico-8,  mode=carts = show game cartridges
        url = f"{BBS_URL}?cat=7&sub=2&mode=carts&page={page}"
        print(f"  Reading listing page {page} — have {len(links)} links so far")

        response = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(response.text, "html.parser")

        # find all a atributes 
        for a in soup.find_all("a", href=True):
            href = a["href"]

            if "tid=" not in href:
                continue

            if href.startswith("http"):
                full_url = href
            elif href.startswith("//"):
                full_url = "https:" + href
            elif href.startswith("/"):
                full_url = BASE_URL + href
            else:
                full_url = BBS_URL + href  

            if full_url not in links:
                links.append(full_url)

            if len(links) >= target:
                break

        page += 1
        time.sleep(delay)

    print(f"Done collecting! get {len(links)} links.\n")
    return links[:target]




def getting_details_from_one_game_link(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except Exception as e:
        print(f"    ERROR: {e}")
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    # name
    name = "N/A"
    title_tag = soup.find("div", class_="bbs-post-title") or soup.find("h1")
    if title_tag:
        name = title_tag.get_text(strip=True)


    # author
    author = "N/A"
    for class_name in ["bbs-username", "username", "uname"]:
        tag = soup.find("a", class_=class_name)
        if tag:
            author = tag.get_text(strip=True)
            break
    if author == "N/A":
        for a in soup.find_all("a", href=True):
            if "uid=" in a["href"] or "/u/" in a["href"]:
                text = a.get_text(strip=True)
                if text:
                    author = text
                    break


    # game art work
    artwork_url = "N/A"
    img = soup.find("img", class_="bbs-cart-img")
    if not img:
        for i in soup.find_all("img"):
            src = i.get("src", "")
            if ".gif" in src or "pico8" in src.lower() or "bbs" in src.lower():
                img = i
                break
    if img:
        src = img.get("src", "")
        artwork_url = (BASE_URL + src) if src.startswith("/") else src

    #game code
    game_code = "N/A"
    iframe = soup.find("iframe")
    if iframe:
        game_code = iframe.get("src", "N/A")
    else:
        p8 = soup.find("a", href=re.compile(r"\.p8"))
        if p8:
            href = p8["href"]
            game_code = (BASE_URL + href) if href.startswith("/") else href

    #liscence
    license_text = "N/A"
    body = soup.find("div", class_="bbs-post-body")
    if body:
        text = body.get_text(" ", strip=True)
        match = re.search(
            r"(CC[\s\-]BY[\w\s\-]*|MIT|GPL[\s\-]?\d?|Apache[\s\-]2\.0|Public Domain)",
            text, re.IGNORECASE
        )
        if match:
            license_text = match.group(0).strip()

 
    # likes
    like_count = "0"
    for class_name in ["bbs-rate-up-count", "bbs-like-count", "like-count", "n-likes"]:
        tag = soup.find(class_=class_name)
        if tag:
            t = tag.get_text(strip=True)
            if t.isdigit():
                like_count = t
                break


    # description
    description = "N/A"
    if body:
        description = body.get_text(" ", strip=True)[:500]


    # comments
    comments = []
    comment_divs = soup.select("div.bbs-comment, div.reply-body, div.comment-body")
    for div in comment_divs[:5]:
        c_author_tag = div.find("a", class_=re.compile("user|uname", re.I))
        c_author = c_author_tag.get_text(strip=True) if c_author_tag else "anon"
        c_body = div.find("div", class_="bbs-post-body") or div
        c_text = c_body.get_text(" ", strip=True)[:200]
        comments.append(f"{c_author}: {c_text}")

    top5 = " | ".join(comments) if comments else "N/A"

    # Return everything as a dictionary (one row in our CSV)
    return {
        "name":          name,
        "author":        author,
        "artwork_url":   artwork_url,
        "game_code":     game_code,
        "license":       license_text,
        "like_count":    like_count,
        "description":   description,
        "top5_comments": top5,
        "source_url":    url,
    }



# main function 

def main():
    print("=" * 50)
    print("  Pico games data getting... ")

    # Collect 100 game links
    links = get_game_links()

    all_games = []

    for i, url in enumerate(links, 1):
        print(f"[{i:>3}/100] {url}")
        game = getting_details_from_one_game_link(url)

        if game:
            all_games.append(game)
            print(f"         Name  : {game['name'][:50]}")
            print(f"         Author: {game['author']}")
            print(f"         Likes : {game['like_count']}")
        else:
            print("         Skipped.")

        time.sleep(delay)

    # Save list of dicts → table → CSV file
    df = pd.DataFrame(all_games)
    df.to_csv("pico8_games.csv", index=False, encoding="utf-8")
    print(f"\nSaved {len(all_games)} games to pico8_games.csv")


if __name__ == "__main__":
    main()