import requests
from bs4 import BeautifulSoup
import json
import time

def scrape_shl_catalog():
    print("Starting SHL catalog scrape...")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    assessments = []
    start = 0
    
    while True:
        url = f"https://www.shl.com/solutions/products/product-catalog/?start={start}&type=1"
        print(f"Fetching: {url}")
        
        try:
            response = requests.get(url, headers=headers, timeout=20)
            print(f"Status code: {response.status_code}")
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Debug: save first page HTML to inspect
            if start == 0:
                with open("debug_page.html", "w", encoding="utf-8") as f:
                    f.write(response.text)
                print("Saved debug_page.html for inspection")
            
            # Try all possible row selectors
            rows = (
                soup.select("table tbody tr") or
                soup.select(".product-catalogue__row") or
                soup.select("[class*='catalogue'] tr") or
                soup.select("[class*='product'] tr") or
                soup.select("tr")
            )
            
            print(f"Found {len(rows)} rows")
            
            found_any = False
            for row in rows:
                link = row.find("a", href=True)
                if link and "/solutions/products/" in link.get("href", ""):
                    name = link.get_text(strip=True)
                    href = link["href"]
                    if not href.startswith("http"):
                        href = "https://www.shl.com" + href
                    
                    if name and href not in [a["url"] for a in assessments]:
                        assessments.append({
                            "name": name,
                            "url": href,
                            "description": name,
                            "test_types": [],
                            "remote_testing": "Unknown",
                            "adaptive": "Unknown"
                        })
                        print(f"  Found: {name}")
                        found_any = True
            
            if not found_any:
                print("No assessments found on this page, stopping.")
                break
                
            start += 12
            time.sleep(1)
            
            if start > 300:
                break
                
        except Exception as e:
            print(f"Error: {e}")
            break
    
    print(f"\nTotal found: {len(assessments)}")
    
    if len(assessments) == 0:
        print("WARNING: No assessments scraped! Check debug_page.html to see what the website returned.")
    else:
        # Enrich with descriptions
        print("\nGetting descriptions...")
        for i, item in enumerate(assessments):
            try:
                print(f"  {i+1}/{len(assessments)}: {item['name']}")
                r = requests.get(item["url"], headers=headers, timeout=10)
                s = BeautifulSoup(r.text, "html.parser")
                for selector in [".product-hero p", ".hero p", "main p", ".description p"]:
                    el = s.select_one(selector)
                    if el:
                        item["description"] = el.get_text(strip=True)[:400]
                        break
                time.sleep(0.5)
            except:
                pass
    
    with open("catalog.json", "w", encoding="utf-8") as f:
        json.dump(assessments, f, indent=2, ensure_ascii=False)
    print("Saved catalog.json!")

if __name__ == "__main__":
    scrape_shl_catalog()