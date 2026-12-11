"""Build the research-only XLSX and PDF using Python's standard library."""
from __future__ import annotations

import csv
import html
import io
import os
import textwrap
import zipfile
from xml.sax.saxutils import escape

ROOT = os.path.dirname(__file__)

# Research leads, not an approved or fully verified top 50. Direct YouTube URLs
# are entered only when a specific channel result was discovered in research.
rows = [
    # name, country/org, category, Egypt relevance, breadth, activity, geographic, ownership, channel, channel_id, evidence, status
    ("Al Qahera News", "Egypt / United Media Services (reported)", "National broadcaster", 5,5,5,5,3,"https://www.youtube.com/@AlQaheraNews","", "https://mpmonitor.org/p/eg-m-00004-2/ ; https://ums.com.eg/en/tv-channels-en/", "Handle / ownership needs direct official confirmation"),
    ("eXtra News", "Egypt / United Media Services", "National broadcaster", 5,5,5,5,4,"https://www.youtube.com/channel/UCGyS7uRX_tmdfAgf-4tsUlg","UCGyS7uRX_tmdfAgf-4tsUlg", "https://ums.com.eg/en/tv-channels-en/ ; https://soterme.com/channels/extra-news", "Channel surfaced in search; exact official linkage needs confirmation"),
    ("Nile News", "Egypt / Egyptian National Media Authority (reported)", "National broadcaster", 5,5,4,5,4,"https://www.youtube.com/channel/UCqNEIF-M6df1pAth2pUVFdQ","UCqNEIF-M6df1pAth2pUVFdQ", "https://egypt.mom-rsf.org/en/findings/findings/", "Search result describes official channel; current authority link needs confirmation"),
    ("Sada El Balad TV", "Egypt / owner unclear in reviewed sources", "National broadcaster", 5,4,5,4,2,"https://www.youtube.com/channel/UCJWuV-EkLmRrGZ4afwUBenw","UCJWuV-EkLmRrGZ4afwUBenw", "https://ums.com.eg/en/tv-channels-en/ ; https://www.youtube.com/channel/UCnjNNx-gJM7IAaPsqJ2x5Vw", "Conflicting candidate channels; neither selected as verified"),
    ("Al Ahram", "Egypt / Al-Ahram Establishment", "Newspaper / publisher", 5,4,3,4,4,"https://www.youtube.com/channel/UCqhZydcSkX5UGx1-zNwhGjw","UCqhZydcSkX5UGx1-zNwhGjw", "https://www.ahram.org.eg/ ; https://egypt.mom-rsf.org/en/media/online/", "Channel candidate; official cross-link and current activity unverified"),
    ("Al Masry Al Youm", "Egypt / Al-Masry Media Corporation (reported)", "Newspaper / publisher", 5,4,3,4,3,"https://www.youtube.com/channel/UCP4rilfFKdjXRC1guWNZ85g","UCP4rilfFKdjXRC1guWNZ85g", "https://www.almasryalyoum.com/ ; https://egypt.mom-rsf.org/en/media/online/", "Candidate surfaced; official link/activity confirmation needed"),
    ("Al Shorouk", "Egypt / Dar El Shorouk (reported)", "Newspaper / publisher", 5,4,4,4,3,"https://www.youtube.com/channel/UCGONWo6kCXGwtyA8SHrHIAw","UCGONWo6kCXGwtyA8SHrHIAw", "https://www.shorouknews.com/ ; https://egypt.mom-rsf.org/en/media/online/", "Search result claims official channel; organization confirmation pending"),
    ("Youm7 / VideoYoum7", "Egypt / ownership requires current corroboration", "Digital-native publisher", 5,5,4,5,2,"https://www.youtube.com/channel/UCbnJMCY2WSvvGdqWrOjo8oQ","UCbnJMCY2WSvvGdqWrOjo8oQ", "https://www.youm7.com/ ; https://statemediamonitor.com/egypt/", "Multiple candidate channels / historic owner reports; official link pending"),
    ("Masrawy", "Egypt / owner requires current corroboration", "Digital-native publisher", 5,4,4,4,2,"https://www.youtube.com/channel/UCpfZqY4SGVhHxF8x4XMWNew","UCpfZqY4SGVhHxF8x4XMWNew", "https://www.masrawy.com/ ; https://egypt.mom-rsf.org/en/media/online/", "Competing channel candidates; do not infer common owner"),
    ("Luxor News Portal", "Egypt / independent local publisher; owner unknown", "Regional publisher", 5,2,3,2,2,"https://www.youtube.com/channel/UCi9OXySC6SaQ14sgurXZzwg","UCi9OXySC6SaQ14sgurXZzwg", "https://www.youtube.com/channel/UCi9OXySC6SaQ14sgurXZzwg", "Search result claims official portal; confirm from publisher site"),
    ("BBC News عربي", "United Kingdom / BBC", "International broadcaster", 4,5,5,5,5,"https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA","UCelk6aHijZq-GJBBB9YpReA", "https://www.bbc.com/arabic ; https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA", "Channel identity strongly indicated; Egypt-specific activity not sampled"),
    ("Al Jazeera Arabic", "Qatar / Al Jazeera Media Network", "Regional broadcaster", 4,5,5,5,4,"https://www.youtube.com/@aljazeera","", "https://network.aljazeera.net/sites/default/files/inline-files/Al-Jazeera-arabic-channel-brochure.pdf ; https://www.aljazeera.net/", "Official channel cross-link cited by network brochure; ID not confirmed"),
    ("Al Arabiya", "Saudi Arabia / MBC Group (reported)", "Regional broadcaster", 4,5,5,5,3,"https://www.youtube.com/@AlArabiya","", "https://www.alarabiya.net/ ; https://openarabic.org/arabic-tv-channels/", "Handle corroborated by a directory; official website cross-link needed"),
    ("Sky News Arabia", "UAE / Sky News Arabia FZ LLC (reported)", "Regional broadcaster", 4,5,5,5,4,"https://www.youtube.com/@skynewsarabia","", "https://www.skynewsarabia.com/ ; https://dalelgo.com/en/channels?platform=youtube", "Directory states verified account; ID not confirmed"),
    ("France 24 Arabic", "France / France Médias Monde", "International broadcaster", 4,5,5,5,5,"https://www.youtube.com/@FRANCE24Arabic","", "https://www.france24.com/ar/ ; https://openarabic.org/arabic-tv-channels/", "Official identity likely; channel ID and Egypt activity need API/official confirmation"),
    ("DW Arabic", "Germany / Deutsche Welle", "International broadcaster", 4,5,5,5,5,"", "", "https://www.dw.com/ar/ ; https://openarabic.org/arabic-tv-channels/", "Official YouTube URL/ID not verified in this pass"),
    ("Asharq News", "Saudi Arabia / SRMG (reported)", "Regional broadcaster", 4,5,4,5,3,"https://www.youtube.com/@AsharqNews","", "https://asharq.com/ ; https://dalelgo.com/en/channels?platform=youtube", "Directory states verified; broadcaster's YouTube source/ID needs confirmation"),
    ("Al Ghad TV", "Egypt-founded / current corporate ownership unclear", "Regional broadcaster", 4,4,3,4,2,"", "", "https://soterme.com/channels/al-ghad-tv", "Official YouTube asserted by third party; actual URL/owner unresolved"),
    ("TeN TV", "Egypt / owner not verified", "National broadcaster", 4,4,3,4,1,"", "", "https://shawwayt.com/en/tools/arab-youtube-rankings/egypt/news", "Candidate discovery only; direct official source needed"),
    ("ON E", "Egypt / UMS association reported", "National broadcaster", 4,4,3,4,3,"", "", "https://ums.com.eg/en/tv-channels-en/ ; https://statemediamonitor.com/egypt/", "Organization presence supported; specific Arabic news channel URL unverified"),
    ("CBC Egypt", "Egypt / UMS association reported", "National broadcaster", 4,4,3,4,3,"", "", "https://ums.com.eg/en/tv-channels-en/ ; https://statemediamonitor.com/egypt/", "Specific news channel/official account unresolved"),
    ("DMC", "Egypt / UMS association reported", "National broadcaster", 4,4,3,4,3,"", "", "https://ums.com.eg/en/tv-channels-en/ ; https://statemediamonitor.com/egypt/", "Specific news channel/official account unresolved"),
    ("Al Hayah", "Egypt / UMS association reported", "National broadcaster", 4,4,3,4,3,"", "", "https://ums.com.eg/en/tv-channels-en/ ; https://statemediamonitor.com/egypt/", "Specific news channel/official account unresolved"),
    ("Al Nahar", "Egypt / owner unclear", "National broadcaster", 4,4,3,4,1,"https://www.youtube.com/channel/UCtpL6HyBK-z16GbJguHf3JQ","UCtpL6HyBK-z16GbJguHf3JQ", "https://www.youtube.com/channel/UCtpL6HyBK-z16GbJguHf3JQ", "Candidate; general programming fit and ownership require validation"),
    ("Al Watan News", "Egypt / ownership unclear", "Newspaper / publisher", 4,4,3,4,1,"", "", "https://www.elwatannews.com/ ; https://egypt.mom-rsf.org/en/media/online/", "Publisher confirmed as a news outlet; YouTube account unresolved"),
    ("Akhbar El Yom", "Egypt / state press institution", "Newspaper / publisher", 4,4,2,4,4,"", "", "https://egypt.mom-rsf.org/en/media/online/ ; https://salamegypt.com/en/pages/news/index.html", "Publisher lead; channel and activity unverified"),
    ("Al Gomhuria", "Egypt / state press institution", "Newspaper / publisher", 4,3,2,4,4,"", "", "https://egypt.mom-rsf.org/en/owners/companies/", "Publisher lead; channel and activity unverified"),
    ("Al Dostor", "Egypt / owner unclear", "Newspaper / publisher", 4,3,3,4,1,"", "", "https://www.dostor.org/ ; https://salamegypt.com/en/pages/news/index.html", "Publisher lead; channel and activity unverified"),
    ("Vetogate", "Egypt / owner unclear", "Digital-native publisher", 4,3,3,4,1,"", "", "https://www.vetogate.com/ ; https://salamegypt.com/en/pages/news/index.html", "Publisher lead; channel and activity unverified"),
    ("Al Wafd", "Egypt / Wafd-affiliated press (reported)", "Newspaper / publisher", 4,3,3,4,2,"", "", "https://www.alwafd.news/ ; https://salamegypt.com/en/pages/news/index.html", "Publisher lead; channel and current ownership unverified"),
    ("Al Bawaba News", "Egypt / owner unclear", "Digital-native publisher", 4,3,3,4,1,"", "", "https://www.albawabhnews.com/ ; https://salamegypt.com/en/pages/news/index.html", "Publisher lead; YouTube identity unverified"),
    ("El Fagr", "Egypt / owner unclear", "Newspaper / publisher", 4,3,3,4,1,"", "", "https://www.elfagr.org/ ; https://egypt.mom-rsf.org/en/media/online/", "Publisher lead; YouTube identity unverified"),
    ("Cairo 24", "Egypt / owner unclear", "Digital-native publisher", 4,4,3,4,1,"", "", "https://www.cairo24.com/ ; https://akhbarmeter.org/publishers", "Publisher lead; YouTube identity unverified"),
    ("Mada Masr", "Egypt / Mada Masr (editorial owner); legal status in flux", "Digital-native publisher", 4,4,3,4,3,"", "", "https://www.madamasr.com/ ; https://apnews.com/article/30a44436f7ef4707355e5611fa3e0626", "Editorial outlet identified; current legal status and channel presence require fresh review"),
    ("Al Mal", "Egypt / owner unclear", "Business publisher", 3,3,2,3,1,"", "", "https://salamegypt.com/en/pages/news/index.html", "Candidate lead; no channel verified"),
    ("Al Borsa", "Egypt / owner unclear", "Business publisher", 3,3,2,3,1,"", "", "https://wuf.unhabitat.org/sites/default/files/2025-06/files/wuf12_report_2025-2.pdf", "Candidate lead; no channel verified"),
    ("MENA (Middle East News Agency)", "Egypt / state news agency", "News agency", 4,5,3,5,4,"", "", "https://www.una-oic.org/en/countries/egypt/", "Agency lead; YouTube channel URL/ownership not verified"),
    ("Al Jazeera Mubasher Misr", "Qatar / Al Jazeera Media Network", "Regional broadcaster", 5,3,1,2,4,"", "", "https://network.aljazeera.net/ ; https://i2arabic.com/en/tv/news", "Historic/legacy Egypt channel listing; current channel activity/status unresolved"),
    ("Al Hadath", "Saudi Arabia / MBC Group (reported)", "Regional broadcaster", 4,4,4,5,3,"", "", "https://www.alarabiya.net/ ; https://getskywall.app/walls/arabic-news/", "Channel and parent link need specific official evidence"),
    ("Al Araby", "Qatar / Alaraby Television Network (reported)", "Regional broadcaster", 4,4,4,5,3,"", "", "https://www.alaraby.com/ ; https://getskywall.app/walls/arabic-news/", "Candidate; official account and ownership evidence to confirm"),
    ("Al Mayadeen", "Lebanon / Al Mayadeen Media Network", "Regional broadcaster", 3,4,4,5,3,"", "", "https://www.almayadeen.net/", "Candidate; official channel URL not established in this pass"),
    ("TRT عربي", "Türkiye / Turkish Radio and Television Corporation", "International broadcaster", 3,5,4,5,5,"", "", "https://www.trtarabi.com/", "Candidate; Egypt-specific coverage and YouTube URL to validate"),
    ("RT Arabic", "Russia / RT", "International broadcaster", 3,5,4,5,3,"", "", "https://arabic.rt.com/ ; https://salamegypt.com/en/pages/news/index.html", "Candidate; current account/ownership evidence to validate"),
    ("CGTN Arabic", "China / China Media Group", "International broadcaster", 3,5,3,5,4,"", "", "https://arabic.cgtn.com/", "Candidate; Egypt coverage and official YouTube URL to validate"),
    ("Alhurra", "United States / Middle East Broadcasting Networks", "International broadcaster", 3,5,1,5,4,"", "", "https://www.alhurra.com/ ; https://apnews.com/article/2cf49a91d141ba6fdcdb1ae9dd740fdf", "Activity materially affected in 2025; not shortlisted without current activity verification"),
    ("Al Mashhad", "UAE / ownership to confirm", "Regional broadcaster", 3,4,4,4,1,"", "", "https://www.almashhad.com/", "Candidate; official YouTube identity and Egypt coverage unverified"),
    ("Roya News", "Jordan / Roya Media Group (reported)", "Regional broadcaster", 3,4,4,4,2,"", "", "https://roya.tv/ ; https://openarabic.org/arabic-tv-channels/", "Candidate; Egypt coverage / official channel cross-link to validate"),
    ("Al Sharq TV", "Egyptian-founded / ownership unclear", "Digital-native broadcaster", 3,3,2,3,1,"", "", "https://shawwayt.com/en/tools/arab-youtube-rankings/egypt/news", "Candidate discovery only; political/editorial classification and owner unverified"),
    ("Al Masryoon", "Egypt / ownership unclear", "Newspaper / publisher", 3,3,2,3,1,"", "", "https://www.una-oic.org/en/countries/egypt/", "Publisher lead; no channel URL verified"),
    ("Al Ahram Gate", "Egypt / Al-Ahram Establishment (reported)", "Digital-native publisher", 4,4,3,4,4,"", "", "https://egypt.mom-rsf.org/en/media/online/", "Publisher/affiliation lead; YouTube identity unverified"),
    ("Alexandria local news (candidate group)", "Egypt / multiple publishers; unknown", "Regional publisher", 5,2,2,1,1,"", "", "https://www.alexandria.gov.eg/ ; https://salamegypt.com/en/pages/news/index.html", "Not a selected channel: distinct official publisher/channel not yet identified"),
    ("Upper Egypt local news (candidate group)", "Egypt / multiple publishers; unknown", "Regional publisher", 5,2,2,1,1,"", "", "https://www.youtube.com/channel/UCi9OXySC6SaQ14sgurXZzwg", "Luxor lead only; not evidence for a region-wide channel"),
]

headers = ["Candidate", "Organization country / parent (evidence status)", "Category", "Language", "Main topics (scope-level; confirm per channel)", "Geographic reporting coverage", "Ownership classification", "Egypt relevance (1-5)", "Breadth (1-5)", "Recent activity (1-5; provisional)", "Coverage within Egypt (1-5)", "Credibility / ownership evidence (1-5)", "Weighted score / 100 (provisional)", "YouTube channel URL", "Channel ID", "Evidence / source URLs", "Verification status / caveat"]
out = []
for r in rows:
    name, org, category, eg, breadth, activity, geo, cred, url, cid, evidence, status = r
    score = round((eg*0.30 + breadth*0.20 + activity*0.20 + geo*0.15 + cred*0.15) * 20, 1)
    if "unclear" in org.casefold() or "unknown" in org.casefold() or "owner not" in org.casefold():
        ownership = "Unknown / unresolved"
    elif "reported" in org.casefold():
        ownership = "Reported; current primary proof incomplete"
    else:
        ownership = "Organization named; specific channel link unverified"
    coverage = ("Egypt governorate/local candidate; extent unverified" if category == "Regional publisher"
                else "Egypt-wide candidate; governorate spread not measured" if org.startswith("Egypt")
                else "Pan-Arab / international service; Egypt coverage share not measured")
    out.append([name, org, category, "Arabic (expected; verify account content)", "General news; Egypt politics, society, economy, culture where relevant", coverage, ownership, eg, breadth, activity, geo, cred, score, url, cid, evidence, status])

out.sort(key=lambda x: (-float(x[12]), x[0].casefold()))
for i, row in enumerate(out, 1): row.insert(0, i)
headers.insert(0, "Provisional rank")

source_rows = [
    ["UMS TV channels", "Organization primary source", "https://ums.com.eg/en/tv-channels-en/", "Company names and network/channel context; does not prove every account URL."],
    ["UMS Arabic TV channels", "Organization primary source", "https://ums.com.eg/tv-channels/", "Arabic organization page."],
    ["Al Qahera News profile", "Independent organization profile", "https://mpmonitor.org/p/eg-m-00004-2/", "Official site/social links as indexed by profile."],
    ["Media Ownership Monitor Egypt: companies", "Independent ownership research", "https://egypt.mom-rsf.org/en/owners/companies/", "Ownership landscape; date and scope caveats apply."],
    ["Media Ownership Monitor Egypt: findings", "Independent ownership research", "https://egypt.mom-rsf.org/en/findings/findings/", "Historic/monitoring findings; not a current corporate registry."],
    ["Media Ownership Monitor Egypt: online outlets", "Independent media inventory", "https://egypt.mom-rsf.org/en/media/online/", "Print/TV digital properties and reported relationships."],
    ["State Media Monitor: Egypt", "Independent secondary ownership analysis", "https://statemediamonitor.com/egypt/", "Useful ownership leads; not primary corporate proof."],
    ["Al Jazeera Arabic channel brochure", "Network primary source", "https://network.aljazeera.net/sites/default/files/inline-files/Al-Jazeera-arabic-channel-brochure.pdf", "Network-issued brochure links to its Arabic YouTube channel."],
    ["Al Jazeera Arabic", "Network primary site", "https://www.aljazeera.net/", "Editorial outlet site; country/ownership still distinguish Qatar-based owner from Egypt coverage."],
    ["BBC Arabic", "Broadcaster primary site", "https://www.bbc.com/arabic", "Broadcaster identity; channel cross-verification still required."],
    ["Sky News Arabia", "Broadcaster primary site", "https://www.skynewsarabia.com/", "Broadcaster identity; ownership structure not resolved here."],
    ["France 24 Arabic", "Broadcaster primary site", "https://www.france24.com/ar/", "Broadcaster identity; channel cross-verification still required."],
    ["Asharq", "Broadcaster primary site", "https://asharq.com/", "Editorial outlet identity; specific channel needs verification."],
    ["DalelGo YouTube directory", "Independent account directory", "https://dalelgo.com/en/channels?platform=youtube", "Directory says accounts are reviewed; secondary, not API verification."],
    ["OpenArabic Arabic TV directory", "Independent candidate discovery", "https://openarabic.org/arabic-tv-channels/", "Used for candidate discovery and country/language leads only."],
    ["Sada El Balad TV", "Outlet site", "https://elbaladtv.net/", "Publisher identity; multiple YouTube candidates remain unresolved."],
    ["Al Masry Al Youm", "Outlet site", "https://www.almasryalyoum.com/", "Publisher identity; channel cross-link to validate."],
    ["Al Shorouk", "Outlet site", "https://www.shorouknews.com/", "Publisher identity; channel cross-link to validate."],
    ["Youm7", "Outlet site", "https://www.youm7.com/", "Publisher identity; multiple candidate channel accounts."],
    ["Masrawy", "Outlet site", "https://www.masrawy.com/", "Publisher identity; competing channel candidates."],
    ["Salam Egypt: news sources", "Secondary candidate directory", "https://salamegypt.com/en/pages/news/index.html", "Broad candidate discovery; not an ownership authority."],
    ["AkhbarMeter publishers", "Independent monitoring project", "https://akhbarmeter.org/publishers", "Egyptian news publisher inventory."],
    ["OIC UNA Egypt country page", "Intergovernmental directory", "https://www.una-oic.org/en/countries/egypt/", "Publisher/agency names and links."],
    ["Soterme eXtra News", "Third-party channel directory", "https://soterme.com/channels/extra-news", "Candidate/account lead only."],
    ["Soterme Al Ghad TV", "Third-party channel directory", "https://soterme.com/channels/al-ghad-tv", "Candidate/account lead only."],
    ["Luxor News Portal candidate", "YouTube search result", "https://www.youtube.com/channel/UCi9OXySC6SaQ14sgurXZzwg", "Search-index result; not a direct page inspection or API confirmation."],
    ["Nile News candidate", "YouTube search result", "https://www.youtube.com/channel/UCqNEIF-M6df1pAth2pUVFdQ", "Search-index result says official; cross-link from public broadcaster not confirmed."],
    ["eXtra News candidate", "YouTube search result", "https://www.youtube.com/channel/UCGyS7uRX_tmdfAgf-4tsUlg", "Search-index result; cross-link not confirmed."],
    ["BBC News Arabic candidate", "YouTube search result", "https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA", "Search-index result; no page scraping performed."],
    ["YouTube API Services Terms", "Primary policy source", "https://developers.google.com/youtube/terms/api-services-terms-of-service", "Must review current terms before API integration."],
    ["YouTube Developer Policies", "Primary policy source", "https://developers.google.com/youtube/terms/developer-policies/", "Retention, use, user controls and restrictions."],
    ["YouTube Derived Metrics Policy", "Primary policy source", "https://developers.google.com/youtube/terms/derived-metrics-policy", "Clarify permitted computation/aggregation and same-owner constraints."],
    ["YouTube captions download API", "Primary API reference", "https://developers.google.com/youtube/v3/docs/captions/download", "Caption retrieval is permission-gated; no caption retrieval was attempted."],
    ["YouTube video trainability", "Primary API reference", "https://developers.google.com/youtube/v3/docs/videos", "Creator training setting does not itself establish broader processing license."],
    ["Mada Masr status reporting (AP)", "Independent news report", "https://apnews.com/article/30a44436f7ef4707355e5611fa3e0626", "Time-sensitive status; re-check before any future use."],
    ["Alhurra funding status (AP)", "Independent news report", "https://apnews.com/article/2cf49a91d141ba6fdcdb1ae9dd740fdf", "Used to flag activity uncertainty; re-check."],
]

def xml_cell(value, row, col):
    ref = f"{col}{row}"
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"><v>{value}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>'

def sheet_xml(data, widths=None):
    columns = ""
    if widths:
        columns = "<cols>" + "".join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i,w in enumerate(widths,1)) + "</cols>"
    rows_xml = []
    for ri, record in enumerate(data,1):
        cells=[]
        for ci,val in enumerate(record,1):
            n=ci; letters=""
            while n:
                n,rem=divmod(n-1,26); letters=chr(65+rem)+letters
            cells.append(xml_cell(val,ri,letters))
        rows_xml.append(f'<row r="{ri}">'+"".join(cells)+"</row>")
    endcol="A"; n=len(data[0]) if data else 1
    while n:
        n,rem=divmod(n-1,26); endcol=chr(65+rem)+endcol if endcol!="A" else chr(65+rem)
    endrow=len(data)
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
      '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
      +columns+'<sheetFormatPr defaultRowHeight="18"/><sheetData>'+"".join(rows_xml)+"</sheetData>"
      + (f'<autoFilter ref="A1:{endcol}{endrow}"/>' if endrow else '') + '</worksheet>')

def make_xlsx(path):
    ranked=[headers]+out[:50]
    inventory_headers=["Candidate","Organization country / parent","Category","Geographic coverage","Ownership classification","YouTube URL","Channel ID","Evidence sources","Verification status"]
    inventory=[[r[1],r[2],r[3],r[6],r[7],r[14],r[15],r[16],r[17]] for r in out]
    methodology=[
      ["Field","Definition / interpretation"],
      ["Purpose","Candidate research snapshot; not a verified or authorized acquisition list."],
      ["Scope","Arabic-language news channels with Egypt relevance: national Egyptian media, Egyptian publishers, regional/international Arabic news channels, local publisher leads."],
      ["Weights","Egypt relevance 30%; breadth 20%; recent publishing activity 20%; Egypt geographic coverage 15%; credibility/identifiable ownership 15%."],
      ["Score scale","Each dimension is provisional 1-5; weighted total = (0.30R + 0.20B + 0.20A + 0.15G + 0.15C) * 20."],
      ["Critical limitation","Search engine result snippets and public organization pages were used; no YouTube pages were opened/scraped and no YouTube API call was made. Scores/activity/IDs must not be treated as audited."],
      ["Selection status","Rows are a ranked candidate shortlist for review, not a substantiated final top 50. Empty YouTube URLs mean identity has not been verified; channel list needs a second validation pass before any use."],
      ["Activity","Observed search-index freshness is not equivalent to a systematic last-published-date measurement; 1-5 values are indicative and low-confidence."],
      ["Ownership labels","Organization country is separated from coverage. Parent ownership is marked reported/unclear where no current primary evidence was found. Similar names are not treated as common ownership."],
      ["Subscriber counts","Excluded from scoring."],
      ["No data processing","No video, audio, captions, transcripts, summaries, embeddings or derived analytics were collected or generated."],
      ["No API data aggregation","No API data collected; future API metrics must be reviewed per content owner and current YouTube terms before storage/aggregation."],
    ]
    questions=[
      ["Area","Question requiring resolution before future YouTube data processing"],
      ["API access","What API project, OAuth/client identity, quota approval and authorized access route will be used? Who is the API customer/controller?"],
      ["Permitted fields","Which Data API fields may be requested, retained, displayed, and for how long under then-current policies?"],
      ["Refresh/deletion","Developer Policies generally require other authorized/non-authorized API data to be deleted or refreshed within 30 days; authorized stats have separate conditions including rechecking authorization and deletion status at least every 30 days. What exact classifications apply to each proposed field and what deletion/revocation workflow is required?"],
      ["Cross-owner aggregation","Current Developer Policies say not to combine API Data from different YouTube content owners; aggregation is limited to channels under the same owner as recognized by YouTube and must be viewable only by that owner. Does this proposed research/product use API Data at all, and what policy-compliant design supports cross-source retrieval? Obtain YouTube/legal clarification before cross-owner API use."],
      ["Derived metrics amendment","The separate Analytics & Reporting amendment permits certain additional analytics metrics after acceptance, but does not by itself establish copyright permission for video/caption processing or resolve the cross-owner API aggregation restriction. Does the intended product qualify, and which exact terms apply?"],
      ["Content storage","Are titles, descriptions, thumbnails, captions, comments, live chat, or other API-returned data stored or cached? What policy/legal basis and limits apply to each?"],
      ["Copyright/licensing","What written permission/license covers text extraction, video/audio/caption use, model input, summarization, embeddings, RAG indexing, derived data, display and redistribution?"],
      ["Public availability","What affirmative rights exist beyond public viewing/embedding? Confirm public availability alone is not treated as AI-processing permission."],
      ["Captions","Are caption rights/API permissions available from each owner? Caption download endpoint authorization and video rights must be confirmed; no caption access is authorized by public visibility."],
      ["AI/training","Does any creator opt-in/trainability setting apply only to that specific purpose, and what additional owner consent is needed for inference, RAG or training?"],
      ["Third-party rights","How will music, footage, guests, wire content, embedded clips and other third-party rights within news videos be cleared?"],
      ["Terms/licensing conflict","Which law, contracts, platform terms, publisher terms and Egyptian data/media rules apply; who provides written legal approval?"],
      ["Source attribution","What source-specific links/attribution, corrections, takedown, dispute and editorial-context rules apply in the future chatbot?"],
      ["Owner identity","What evidence standard is required before grouping channels under one owner or applying same-owner policy conditions?"],
      ["Policy review","Who owns recurring review of API terms, developer policies, copyright permissions and retention controls?"],
    ]
    category_counts={}; owner_counts={}; country_counts={}
    for row in out:
        category_counts[row[3]]=category_counts.get(row[3],0)+1
        owner_counts[row[6]]=owner_counts.get(row[6],0)+1
        country=row[2].split(" / ")[0]
        country_counts[country]=country_counts.get(country,0)+1
    summary=[["Measure","Category / value","Count / note"],
             ["Candidate inventory","All exploratory leads",len(out)],
             ["Provisional shortlist","Ranked candidate rows",min(50,len(out))],
             ["Geographic scope","Egypt-wide candidates","Governorate spread unmeasured"],
             ["Geographic scope","Pan-Arab/international candidates","Egypt share unmeasured"],
             ["Category breakdown","Counts below","Inventory leads; not verified active channels"]]
    summary += [["Category",k,v] for k,v in sorted(category_counts.items())]
    summary += [["Ownership evidence",k,v] for k,v in sorted(owner_counts.items())]
    summary += [["Organization country",k,v] for k,v in sorted(country_counts.items())]
    sheets=[("Ranked 50",ranked,[10,30,34,24,14,54,43,12,11,13,13,15,17,45,30,58,55]),
            ("Candidate inventory",[inventory_headers]+inventory,[30,35,26,48,45,48,30,58,55]),
            ("Breakdowns",summary,[30,70,65]),
            ("Methodology",methodology,[30,115]),("Open questions",questions,[25,120]),("Sources",[["Source","Source class","URL","Research use / limitation"]]+source_rows,[34,35,70,90])]
    content_types=['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>','<Default Extension="xml" ContentType="application/xml"/>','<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>','<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    for i in range(1,len(sheets)+1): content_types.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'+''.join(content_types)+'</Types>')
        z.writestr("_rels/.rels",'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        names=''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,(name,_,_) in enumerate(sheets,1))
        z.writestr("xl/workbook.xml",'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'+names+'</sheets></workbook>')
        rels=''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(sheets)+1))
        rels+=f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        z.writestr("xl/_rels/workbook.xml.rels",'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+rels+'</Relationships>')
        z.writestr("xl/styles.xml",'<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font><sz val="10"/><name val="Calibri"/></font></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf xfId="0"/></cellXfs></styleSheet>')
        for i,(_,data,widths) in enumerate(sheets,1): z.writestr(f"xl/worksheets/sheet{i}.xml",sheet_xml(data,widths))

def pdf_escape(s):
    s=s.encode("ascii","replace").decode("ascii")
    return s.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")

def make_pdf(path):
    category_counts={}; ownership_counts={}
    for row in out:
        category_counts[row[3]]=category_counts.get(row[3],0)+1
        ownership_counts[row[6]]=ownership_counts.get(row[6],0)+1
    category_breakdown="Category counts in the 52-row candidate inventory: "+"; ".join(f"{k}: {v}" for k,v in sorted(category_counts.items()))+"."
    ownership_breakdown="Ownership evidence classes: "+"; ".join(f"{k}: {v}" for k,v in sorted(ownership_counts.items()))+". These are research-label counts, not verified ownership totals."
    paragraphs=[
      "Egypt-focused Arabic news YouTube channels",
      "Research snapshot | 29 November 2026",
      "",
      "STATUS: This is a candidate inventory and provisional ranking, not a verified final top 50. Search results and organization sources support broad discovery, but many channel identities, current activity records and ownership links still need direct confirmation through official links or authorized API access.",
      "",
      "Scope and method",
      "The scope covers Egyptian national broadcasters, newspapers and media organizations, Arabic regional and international broadcasters that cover Egypt, local Egyptian publishers, and digital-native Arabic news outlets. Candidate discovery used organization websites, independent ownership research and search-index results. YouTube channel pages were not opened or scraped, no API was called, and no video/audio/caption content was accessed.",
      "",
      "Scores use the requested weights: Egypt relevance 30%, breadth 20%, publishing activity 20%, Egypt geographic coverage 15%, and credibility/identifiable ownership 15%. Each input is a provisional 1-5 assessment; weighted total is out of 100. Subscriber counts were not used. Activity scores are low-confidence because search freshness is not a systematic publishing audit. The spreadsheet contains the row-level provisional score and evidence caveat.",
      "",
      "What the candidate evidence supports",
      "UMS identifies several Egyptian television properties and Cairo News / Extra News in its channel portfolio. Media Ownership Monitor and State Media Monitor provide useful ownership leads, but historic or secondary ownership observations are not treated as definitive current title-by-title proof. Search results surfaced specific channel IDs for Nile News, eXtra News, BBC News Arabic, Al Ahram, Al Masry Al Youm, Al Shorouk, Youm7, Masrawy, Luxor News Portal and Sada El Balad; where competing accounts appeared, neither is called verified without an official cross-link.",
      "",
      "Preliminary ranked leaders (not final selection)",
    ]
    for r in out[:15]: paragraphs.append(f"{r[0]}. {r[1]} - provisional score {r[13]}/100; {r[17]}")
    paragraphs += ["", "Category and geography observations", "The candidate set includes national broadcasters, newspaper publishers, digital-native outlets, regional broadcasters, international broadcasters, business media, news agencies and local/regional leads. Egypt-based organizations are distinguished from foreign broadcasters whose coverage includes Egypt. Local governorate coverage remains materially under-verified: one Luxor portal lead does not establish a systematic nationwide regional publisher set.", category_breakdown, "", "Ownership and verification", "Verified ownership requires primary corporate evidence or a clearly attributable official statement. Reported ownership is retained with a source caveat. Unknown ownership stays unknown. Similar channel names, shared branding, or overlapping websites are not sufficient to merge accounts. The workbook has explicit URL, channel ID, evidence and verification-status columns; blank channel URL means not verified in this research pass.", ownership_breakdown, "", "YouTube API, copyright and licensing questions", "Before any collection or processing, resolve API authorization and quota; permitted fields and retention; refresh/deletion and revocation behavior; cross-owner aggregation; rights to store titles/descriptions/captions and derive analytics; written licenses for text extraction, summarization, embeddings, RAG and display; third-party footage/music rights; caption endpoint permissions; creator opt-in scope versus broader processing rights; applicable laws/terms and legal approval; attribution, corrections, takedown and editorial-context rules; ownership evidence standard; and recurring policy review. Public availability alone is not treated as permission for AI processing. No content processing was performed.", "", "Research boundaries and limits", "No scraping, downloading, transcription, summarization, embedding, model training, derived analytics or cross-owner API aggregation occurred. No YouTube API was used. Search snippets are discovery evidence and not API-verified metadata. The requested final top 50 cannot be responsibly certified from this pass: complete official-channel cross-links, current activity sampling, owner evidence and broad governorate coverage remain open. The XLSX is intended for review and a targeted verification pass, not ingestion or implementation approval.", "", "Core sources", "UMS channel portfolio: https://ums.com.eg/en/tv-channels-en/", "Media Ownership Monitor Egypt: https://egypt.mom-rsf.org/en/owners/companies/ and https://egypt.mom-rsf.org/en/media/online/", "State Media Monitor: https://statemediamonitor.com/egypt/", "Al Jazeera Arabic brochure: https://network.aljazeera.net/sites/default/files/inline-files/Al-Jazeera-arabic-channel-brochure.pdf", "Independent channel directory: https://dalelgo.com/en/channels?platform=youtube", "Candidate discovery directories: https://openarabic.org/arabic-tv-channels/ and https://salamegypt.com/en/pages/news/index.html", "Official YouTube policy references: https://developers.google.com/youtube/terms/developer-policies/ ; https://developers.google.com/youtube/terms/api-services-terms-of-service ; https://developers.google.com/youtube/terms/derived-metrics-policy"]
    lines=[]
    for p in paragraphs:
        if not p: lines.append(""); continue
        lines.extend(textwrap.wrap(p,width=92,break_long_words=True,break_on_hyphens=False) or [""])
    pages=[lines[i:i+48] for i in range(0,len(lines),48)]
    objs=[]
    def add(s): objs.append(s if isinstance(s,bytes) else s.encode("latin1","replace")); return len(objs)
    font=add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids=[]; content_ids=[]
    for pno,page in enumerate(pages,1):
        content="BT /F1 9 Tf 48 750 Td 12 TL\n"
        for line in page:
            content += f"({pdf_escape(line)}) Tj T*\n"
        content += f"(Page {pno}) Tj ET"
        cid=add(f"<< /Length {len(content.encode('latin1','replace'))} >>\nstream\n{content}\nendstream")
        pid=add(b"")
        page_ids.append(pid); content_ids.append(cid)
    pages_obj=add(b"")
    for pid,cid in zip(page_ids,content_ids):
        objs[pid-1]=f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font} 0 R >> >> /Contents {cid} 0 R >>".encode()
    objs[pages_obj-1]=f"<< /Type /Pages /Kids [{' '.join(f'{x} 0 R' for x in page_ids)}] /Count {len(page_ids)} >>".encode()
    catalog=add(f"<< /Type /Catalog /Pages {pages_obj} 0 R >>")
    data=bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"); offsets=[0]
    for i,obj in enumerate(objs,1):
        offsets.append(len(data)); data.extend(f"{i} 0 obj\n".encode()); data.extend(obj); data.extend(b"\nendobj\n")
    xref=len(data); data.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]: data.extend(f"{off:010d} 00000 n \n".encode())
    data.extend(f"trailer << /Size {len(objs)+1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    with open(path,"wb") as f:f.write(data)

if __name__ == "__main__":
    os.makedirs(ROOT,exist_ok=True)
    with open(os.path.join(ROOT,"candidate_inventory.csv"),"w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(headers); w.writerows(out)
    make_xlsx(os.path.join(ROOT,"egypt_arabic_news_youtube_research.xlsx"))
    make_pdf(os.path.join(ROOT,"methodology_and_findings.pdf"))
