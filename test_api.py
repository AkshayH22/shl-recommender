import urllib.request
import json

url = "http://127.0.0.1:8000/chat"
data = json.dumps({
    "messages": [
        {"role": "user", "content": "I need to hire a Java developer"}
    ]
}).encode("utf-8")

req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
response = urllib.request.urlopen(req)
result = json.loads(response.read().decode("utf-8"))

print("REPLY:", result["reply"])
print("RECOMMENDATIONS:", result["recommendations"])
print("END:", result["end_of_conversation"])