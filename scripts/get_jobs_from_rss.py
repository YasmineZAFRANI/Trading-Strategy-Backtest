import feedparser
import pandas as pd
from datetime import datetime
import os

def fetch_rss_jobs(rss_url, output_folder):
    # Lire le flux RSS
    feed = feedparser.parse(rss_url)

    offers = []

    for entry in feed.entries:
        offer = {
            "Titre": entry.title,
            "Lien": entry.link,
            "Résumé": entry.summary,
            "Date de publication": entry.published,
            "Date de récupération": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        offers.append(offer)

    # Créer un DataFrame
    df = pd.DataFrame(offers)

    # Chemin de sortie
    output_path = os.path.join(output_folder, f"offres_recues_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")

    # Sauvegarder en Excel
    df.to_excel(output_path, index=False)
    print(f"✅ {len(offers)} offres sauvegardées dans {output_path}")
