import praw
import csv

# === CONFIGURATION ===
CLIENT_ID = "I0Bmj01eMiyPxOeQfDpdng"
CLIENT_SECRET = "gBHg22NOddMNDVFnglE_0uxlb-9uHQ"
USER_AGENT = "CommentScraper/1.0 by Nguvlra"
SUBREDDITS = ["vozforums", "VietNamNation", "TroChuyenLinhTinh"]
POST_LIMIT = 50  # Number of posts to scrape per subreddit

# === SETUP ===
reddit = praw.Reddit(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    user_agent=USER_AGENT
)

# === SCRAPE COMMENTS ===
with open("reddit_comments.csv", "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["subreddit", "post_title", "comment_body", "author", "score", "created_utc"])

    for sub_name in SUBREDDITS:
        subreddit = reddit.subreddit(sub_name)
        print(f"\n📥 Scraping subreddit: {sub_name}")

        for post in subreddit.hot(limit=POST_LIMIT):
            print(f"  🔸 Post: {post.title}")
            post.comments.replace_more(limit=0)  # Load all comments

            for comment in post.comments.list():
                writer.writerow([
                    sub_name,  # include subreddit name
                    post.title,
                    comment.body.replace("\n", " ").strip(),
                    str(comment.author),
                    comment.score,
                    comment.created_utc
                ])

print("✅ Done! Comments saved to reddit_comments.csv")
