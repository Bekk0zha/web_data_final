import arxiv
import pandas as pd

# No authentication needed!
search = arxiv.Search(
    query = "cat:cs.LG OR cat:cs.AI OR cat:cs.CV OR cat:stat.ML",
    max_results = 10000,
    sort_by = arxiv.SortCriterion.SubmittedDate
)

papers = []
for result in search.results():
    papers.append({
        'id': result.entry_id.split('/')[-1],
        'title': result.title,
        'abstract': result.summary,
        'authors': [a.name for a in result.authors],
        'published': result.published,
        'primary_category': result.primary_category,
        'categories': result.categories,
        'pdf_url': result.pdf_url
    })

df_arxiv = pd.DataFrame(papers)
df_arxiv.to_pickle('arxiv_2020_2025.pkl')
