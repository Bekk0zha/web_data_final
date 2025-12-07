import requests
import pandas as pd
import time

token = "ghp_XXXXXXXXXXXXXXXXXXXXXXXX"
headers = {"Authorization": f"token {token}"}

repos = []
for page in range(1, 51):  # 50 pages × 100 = 5,000 repos
    url = f"https://api.github.com/search/repositories?q=topic:machine-learning+language:python+created:>=2020-01-01&sort=stars&order=desc&per_page=100&page={page}"
    r = requests.get(url, headers=headers)
    data = r.json()

    for item in data.get('items', []):
        repos.append({
            'name': item['name'],
            'full_name': item['full_name'],
            'description': item['description'],
            'stars': item['stargazers_count'],
            'forks': item['forks_count'],
            'language': item['language'],
            'created_at': item['created_at'],
            'pushed_at': item['pushed_at'],
            'topics': item['topics'],
            'html_url': item['html_url'],
            'readme_url': item['html_url'] + "/blob/main/README.md"
        })
    time.sleep(6)  # stay safe under rate limit

df_github = pd.DataFrame(repos)
df_github.to_pickle('github_ml_repos.pkl')