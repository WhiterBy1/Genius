import os
import re
import asyncio
import uuid
import httpx
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, String, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime, timezone
from typing import Optional

load_dotenv()

OPENROUTER_API_KEY   = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL     = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
WEBSAYS_API_KEY      = os.getenv("WEBSAYS_API_KEY", "mock")
NEWSDATA_API_KEY     = os.getenv("NEWSDATA_API_KEY", "")
GNEWS_API_KEY        = os.getenv("GNEWS_API_KEY", "")
EVENTBRITE_API_KEY   = os.getenv("EVENTBRITE_API_KEY", "")

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

DATABASE_URL = "sqlite:///./juventudcosta.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

VALID_CATEGORIES = {"EMPLEO", "EMPRENDIMIENTO", "INCIDENCIA", "SALUD", "LIDERAZGO", "EVENTO"}


class Opportunity(Base):
    __tablename__ = "opportunities"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String)
    summary = Column(Text)
    raw_content = Column(Text)
    image_url = Column(String, nullable=True)
    source_url = Column(String, unique=True)
    category = Column(String)
    city = Column(String)
    published_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# OpenRouter helpers
# ---------------------------------------------------------------------------

def strip_markdown(text: str) -> str:
    """Remove markdown formatting that AI models emit even when told not to."""
    text = re.sub(r'\*{1,3}([^*\n]+)\*{1,3}', r'\1', text)   # **bold**, *italic*
    text = re.sub(r'_{1,2}([^_\n]+)_{1,2}', r'\1', text)      # __bold__, _italic_
    text = re.sub(r'`([^`\n]+)`', r'\1', text)                 # `code`
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE) # ## headers
    text = re.sub(r'^[\-\*•:]\s+', '', text, flags=re.MULTILINE)  # bullet points
    return text.strip()


async def summarize(raw_text: str) -> str:
    fallback = "Oportunidad disponible en la Costa Caribe. Ver enlace para más detalles."
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Eres un asistente que resume oportunidades para jóvenes de la Costa Caribe colombiana. "
                                "Resume en EXACTAMENTE 2 oraciones en español claro para jóvenes de 16-28 años. "
                                "Incluye qué es, para quién y cómo acceder. "
                                "IMPORTANTE: responde SOLO las 2 oraciones. "
                                "PROHIBIDO usar markdown, asteriscos, guiones, negritas o cualquier formato especial."
                            ),
                        },
                        {"role": "user", "content": raw_text},
                    ],
                    "max_tokens": 150,
                },
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            return strip_markdown(raw)
    except Exception:
        return fallback


def _classify_local(text: str) -> str:
    """Keyword fallback when AI is unavailable or returns garbage."""
    text_lower = text.lower()
    scores: dict[str, int] = {cat: 0 for cat in VALID_CATEGORIES}
    keywords = {
        "EMPLEO":          ["empleo", "trabajo", "vacante", "contrato", "salario", "hoja de vida",
                            "auxiliar", "cargo", "bachiller", "técnico", "empresa busca", "remuneración"],
        "EMPRENDIMIENTO":  ["emprendimiento", "emprendedor", "negocio", "capital semilla", "startup",
                            "innovación", "innpulsa", "sena", "idea de negocio", "financiación", "fondo"],
        "INCIDENCIA":      ["incidencia", "política pública", "consejo", "gobernación", "alcaldía",
                            "foro", "participación", "ciudadana", "veeduría", "debate", "candidato"],
        "SALUD":           ["salud", "mental", "bienestar", "hospital", "médico", "clínica",
                            "taller de salud", "psicología", "nutrición", "enfermería"],
        "LIDERAZGO":       ["liderazgo", "líder", "escuela de liderazgo", "paz", "formación",
                            "fundación", "juventud", "voluntariado", "clima", "ambiental", "comunidad"],
        "EVENTO":          ["hackathon", "hack", "evento", "taller", "workshop", "conferencia",
                            "congreso", "summit", "meetup", "gdg", "google developer", "bootcamp",
                            "sprint", "competencia", "concurso", "maratón de programación",
                            "fca", "devfest", "open day", "jornada académica", "feria universitaria"],
    }
    for cat, words in keywords.items():
        for word in words:
            if word in text_lower:
                scores[cat] += 1
    best = max(scores, key=lambda c: scores[c])
    return best if scores[best] > 0 else "EMPLEO"


async def classify(raw_text: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Eres un clasificador estricto. "
                                "Debes responder ÚNICAMENTE con una de estas palabras exactas, sin puntuación ni explicación: "
                                "EMPLEO, EMPRENDIMIENTO, INCIDENCIA, SALUD, LIDERAZGO, EVENTO"
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                "Clasifica el siguiente texto según su tema principal:\n"
                                "- EMPLEO: trabajo, vacantes, contratos, pasantías, prácticas\n"
                                "- EMPRENDIMIENTO: negocios, capital semilla, startups, cursos SENA de negocios\n"
                                "- INCIDENCIA: política pública, consejos de juventud, foros ciudadanos, veedurías\n"
                                "- SALUD: salud mental, talleres de bienestar, medicina, nutrición\n"
                                "- LIDERAZGO: liderazgo, formación de líderes, voluntariado, medio ambiente, paz\n"
                                "- EVENTO: hackathon, taller, workshop, conferencia, meetup, GDG, bootcamp, feria universitaria, DevFest, competencia\n\n"
                                f"Texto: {raw_text}\n\n"
                                "Categoría:"
                            ),
                        },
                    ],
                    "max_tokens": 15,
                },
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"].strip().upper()
            # Scan the whole response — handles "La categoría es LIDERAZGO." etc.
            for cat in VALID_CATEGORIES:
                if cat in raw:
                    return cat
    except Exception:
        pass

    # Fallback: local keyword scoring
    return _classify_local(raw_text)


async def generate_title(raw_text: str) -> str:
    """Short descriptive title (max 10 words), plain text, no markdown."""
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Eres un redactor de titulares para oportunidades juveniles. "
                                "Crea un título concreto de entre 5 y 10 palabras que mencione "
                                "la organización o tipo de oportunidad y a quién va dirigida. "
                                "Ejemplo correcto: 'SENA abre cursos gratuitos de emprendimiento digital'. "
                                "PROHIBIDO: comillas, asteriscos, guiones al inicio, markdown de cualquier tipo. "
                                "Responde SOLO el título, sin punto final."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Texto de la oportunidad:\n{raw_text}",
                        },
                    ],
                    "max_tokens": 40,
                },
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            title = strip_markdown(raw).strip('"').strip("'").strip(".")
            # Fallback if AI returns something too short or too long
            if len(title) < 10 or len(title) > 120:
                return raw_text[:80] + ("..." if len(raw_text) > 80 else "")
            return title
    except Exception:
        return raw_text[:80] + ("..." if len(raw_text) > 80 else "")


# ---------------------------------------------------------------------------
# Websays / mock posts
# ---------------------------------------------------------------------------

MOCK_POSTS = [
    {
        "text": "La Alcaldía de Cartagena abre convocatoria para 200 jóvenes entre 18-28 años en el programa Empleo Joven. Subsidio de $500.000 mensuales durante 3 meses. Inscripciones hasta el 30 de junio en el portal de la Alcaldía de Cartagena.",
        "image_url": "https://picsum.photos/seed/empleo-cartagena/800/450",
        "source_url": "https://www.cartagena.gov.co",
        "published_at": datetime(2025, 5, 20),
    },
    {
        "text": "Fundación Mi Sangre lanza la Escuela de Liderazgo Paz a la Calle 2025 para jóvenes de Barranquilla, Cartagena y Montería. Sin costo. Postúlate antes del 15 de junio en fundacionmisangre.org",
        "image_url": "https://picsum.photos/seed/misangre-liderazgo/800/450",
        "source_url": "https://fundacionmisangre.org",
        "published_at": datetime(2025, 5, 18),
    },
    {
        "text": "SENA Regional Bolívar ofrece cursos gratuitos de emprendimiento digital para jóvenes de la Costa Caribe. Modalidad virtual. Cupos limitados. Inscríbete en sena.edu.co — oferta vigente para mayo y junio.",
        "image_url": "https://picsum.photos/seed/sena-emprendimiento/800/450",
        "source_url": "https://www.sena.edu.co",
        "published_at": datetime(2025, 5, 15),
    },
    {
        "text": "El Ministerio de Salud y Protección Social promueve talleres gratuitos de salud mental para jóvenes universitarios de la región Caribe. Modalidad virtual y presencial. Consulta fechas y registro en minsalud.gov.co",
        "image_url": "https://picsum.photos/seed/salud-mental-caribe/800/450",
        "source_url": "https://www.minsalud.gov.co",
        "published_at": datetime(2025, 5, 22),
    },
    {
        "text": "iNNpulsa Colombia abre convocatoria de Capital Semilla para emprendimientos de jóvenes entre 18-35 años. Hasta $30 millones en financiación no reembolsable para tu idea de negocio. Aplica en innpulsacolombia.com — cierre 30 de junio.",
        "image_url": "https://picsum.photos/seed/innpulsa-semilla/800/450",
        "source_url": "https://www.innpulsacolombia.com",
        "published_at": datetime(2025, 5, 21),
    },
    {
        "text": "La Gobernación del Atlántico abre inscripciones para el Consejo Departamental de Juventud. Si tienes entre 14-28 años y quieres incidir en políticas públicas del departamento, postúlate antes del 10 de junio en atlantico.gov.co",
        "image_url": "https://picsum.photos/seed/gobatlantico-juventud/800/450",
        "source_url": "https://www.atlantico.gov.co",
        "published_at": datetime(2025, 5, 19),
    },
    {
        "text": "Empresa de tecnología en Barranquilla busca 15 auxiliares de datos sin experiencia previa. Contrato a término fijo por 6 meses con posibilidad de renovación. Requisito: bachiller o técnico. Envía tu hoja de vida al correo empleos@tecnocostena.com",
        "image_url": "https://picsum.photos/seed/tech-barranquilla/800/450",
        "source_url": "https://co.linkedin.com/jobs",
        "published_at": datetime(2025, 5, 23),
    },
    {
        "text": "El Ministerio de Ambiente y Desarrollo Sostenible convoca a jóvenes líderes de la Costa Caribe para el Foro Ambiental Caribe 2025 en Santa Marta el 14 de junio. Viáticos cubiertos para participantes de otras ciudades. Registro gratuito en minambiente.gov.co",
        "image_url": "https://picsum.photos/seed/foro-ambiental-caribe/800/450",
        "source_url": "https://www.minambiente.gov.co",
        "published_at": datetime(2025, 5, 17),
    },
]


# ---------------------------------------------------------------------------
# Free data sources
# ---------------------------------------------------------------------------

RSS_FEEDS = [
    # Gobierno y organizaciones
    "https://www.sena.edu.co/rss/",
    "https://innpulsacolombia.com/feed",
    "https://www.mintrabajo.gov.co/rss",
    "https://www.minsalud.gov.co/Paginas/RSS.aspx",
    "https://colombiajoven.gov.co/feed",
    "https://prosperidadsocial.gov.co/feed",
    "https://www.atlantico.gov.co/feed",
    "https://www.cartagena.gov.co/rss",
    # Universidades Costa Caribe
    "https://www.uninorte.edu.co/feed",
    "https://www.unicartagena.edu.co/feed",
    "https://www.uniatlantico.edu.co/feed",
    "https://www.unimagdalena.edu.co/feed",
    "https://www.unicordoba.edu.co/feed",
    "https://www.unisucre.edu.co/feed",
    # Tecnología y eventos
    "https://devpost.com/hackathons.atom",
    "https://developers.googleblog.com/feeds/posts/default",
]

NEWS_QUERIES = [
    "convocatoria jóvenes Costa Caribe Colombia",
    "empleo emprendimiento jóvenes Cartagena Barranquilla",
    "oportunidades juventud Colombia Caribe 2025",
    "hackathon Colombia 2025",
    "GDG Google Developer Colombia evento",
    "evento tecnología universitarios Colombia Caribe",
]

EVENT_QUERIES = [
    "hackathon Barranquilla Cartagena",
    "GDG Colombia developer event",
    "tech event Colombia Caribbean youth",
]

HEADERS = {"User-Agent": "Mozilla/5.0 JuventudCosta/1.0"}


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _parse_date_rss(raw: str) -> datetime:
    try:
        return parsedate_to_datetime(raw).replace(tzinfo=None)
    except Exception:
        return datetime.now(timezone.utc).replace(tzinfo=None)


def _parse_date_iso(raw: str) -> datetime:
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return datetime.now(timezone.utc).replace(tzinfo=None)


def _parse_xml(xml_text: str) -> list[dict]:
    posts = []
    try:
        root = ET.fromstring(xml_text)
        NS = {
            "media":   "http://search.yahoo.com/mrss/",
            "content": "http://purl.org/rss/1.0/modules/content/",
            "atom":    "http://www.w3.org/2005/Atom",
        }

        # ── RSS 2.0 ──────────────────────────────────────────────────
        for item in root.findall(".//item")[:15]:
            title = _clean(item.findtext("title", ""))
            desc  = _clean(item.findtext("description", ""))
            link  = (item.findtext("link") or "").strip()
            date  = _parse_date_rss(item.findtext("pubDate", ""))

            image_url = None
            enc = item.find("enclosure")
            if enc is not None and "image" in enc.get("type", ""):
                image_url = enc.get("url")
            if not image_url:
                mt = item.find("media:thumbnail", NS)
                if mt is not None:
                    image_url = mt.get("url")

            text = f"{title}. {desc}".strip(". ") if desc else title
            if link and text:
                posts.append({"text": text, "image_url": image_url,
                              "source_url": link, "published_at": date})

        # ── Atom ─────────────────────────────────────────────────────
        if not posts:
            A = "http://www.w3.org/2005/Atom"
            for entry in root.findall(f".//{{{A}}}entry")[:15]:
                title   = _clean((entry.findtext(f"{{{A}}}title") or ""))
                summary = _clean((entry.findtext(f"{{{A}}}summary") or ""))
                link_el = entry.find(f"{{{A}}}link")
                link    = (link_el.get("href", "") if link_el is not None else "").strip()
                pub     = entry.findtext(f"{{{A}}}published", "")
                date    = _parse_date_iso(pub)

                text = f"{title}. {summary}".strip(". ") if summary else title
                if link and text:
                    posts.append({"text": text, "image_url": None,
                                  "source_url": link, "published_at": date})
    except Exception:
        pass
    return posts


async def _fetch_rss(url: str) -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=12, follow_redirects=True) as c:
            r = await c.get(url, headers=HEADERS)
            r.raise_for_status()
            return _parse_xml(r.text)
    except Exception:
        return []


async def _fetch_newsdata(query: str) -> list[dict]:
    key = os.getenv("NEWSDATA_API_KEY", "")
    if not key:
        return []
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(
                "https://newsdata.io/api/1/news",
                params={"apikey": key, "q": query, "country": "co",
                        "language": "es", "category": "business,education,health"},
            )
            r.raise_for_status()
            posts = []
            for item in r.json().get("results", []):
                title = item.get("title", "")
                desc  = item.get("description") or item.get("content", "")
                text  = _clean(f"{title}. {desc}".strip(". "))
                link  = item.get("link", "")
                if not link or not text:
                    continue
                posts.append({
                    "text": text,
                    "image_url": item.get("image_url"),
                    "source_url": link,
                    "published_at": _parse_date_iso(item.get("pubDate", "")),
                })
            return posts
    except Exception:
        return []


async def _fetch_gnews(query: str) -> list[dict]:
    key = os.getenv("GNEWS_API_KEY", "")
    if not key:
        return []
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(
                "https://gnews.io/api/v4/search",
                params={"q": query, "lang": "es", "country": "co",
                        "max": 10, "token": key},
            )
            r.raise_for_status()
            posts = []
            for item in r.json().get("articles", []):
                title = item.get("title", "")
                desc  = item.get("description", "")
                text  = _clean(f"{title}. {desc}".strip(". "))
                link  = item.get("url", "")
                if not link or not text:
                    continue
                posts.append({
                    "text": text,
                    "image_url": item.get("image"),
                    "source_url": link,
                    "published_at": _parse_date_iso(item.get("publishedAt", "")),
                })
            return posts
    except Exception:
        return []


async def _fetch_eventbrite(query: str) -> list[dict]:
    if not EVENTBRITE_API_KEY:
        return []
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(
                "https://www.eventbriteapi.com/v3/events/search/",
                headers={"Authorization": f"Bearer {EVENTBRITE_API_KEY}"},
                params={
                    "q": query,
                    "location.address": "Colombia",
                    "expand": "venue,logo",
                    "sort_by": "date",
                    "page_size": 10,
                },
            )
            r.raise_for_status()
            posts = []
            for ev in r.json().get("events", []):
                title = ev.get("name", {}).get("text", "")
                desc  = ev.get("description", {}).get("text", "") or ""
                url   = ev.get("url", "")
                if not url or not title:
                    continue

                text = _clean(f"{title}. {desc[:300]}".strip(". ") if desc else title)

                image_url = None
                logo = ev.get("logo") or {}
                image_url = logo.get("url") or (logo.get("original") or {}).get("url")

                city = "Costa Caribe"
                venue = ev.get("venue") or {}
                addr  = venue.get("address") or {}
                city  = addr.get("city") or addr.get("region") or "Costa Caribe"

                try:
                    published_at = datetime.fromisoformat(ev["start"]["local"])
                except Exception:
                    published_at = datetime.now(timezone.utc).replace(tzinfo=None)

                posts.append({"text": text, "image_url": image_url,
                              "source_url": url, "published_at": published_at,
                              "city": city})
            return posts
    except Exception:
        return []


async def fetch_posts() -> list[dict]:
    """Run all free sources in parallel and merge results."""

    # Websays real (si está configurado)
    if WEBSAYS_API_KEY != "mock":
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.get(
                    "https://api.websays.com/v1/posts",
                    headers={"Authorization": f"Bearer {WEBSAYS_API_KEY}"},
                    params={"keywords": "jóvenes Costa Caribe Colombia oportunidades"},
                )
                r.raise_for_status()
                raw = r.json()
                return [
                    {"text": i.get("text", ""), "image_url": i.get("image_url"),
                     "source_url": i.get("url", ""),
                     "published_at": _parse_date_iso(i.get("published_at", ""))}
                    for i in raw.get("posts", [])
                ]
        except Exception:
            pass  # cae a las fuentes gratuitas

    # Todas las fuentes gratuitas en paralelo
    tasks = (
        [_fetch_rss(feed) for feed in RSS_FEEDS]
        + [_fetch_newsdata(q) for q in NEWS_QUERIES]
        + [_fetch_gnews(q) for q in NEWS_QUERIES]
        + [_fetch_eventbrite(q) for q in EVENT_QUERIES]
    )
    batches = await asyncio.gather(*tasks, return_exceptions=True)

    seen: set[str] = set()
    posts: list[dict] = []
    for batch in batches:
        if isinstance(batch, (Exception, BaseException)) or not batch:
            continue
        for post in batch:
            url = post.get("source_url", "").strip()
            if url and url not in seen:
                seen.add(url)
                posts.append(post)

    print(f"📡 Fuentes externas: {len(posts)} posts únicos encontrados")
    return posts if posts else MOCK_POSTS


# ---------------------------------------------------------------------------
# City detection
# ---------------------------------------------------------------------------

def detect_city(text: str) -> str:
    cities = ["Cartagena", "Barranquilla", "Valledupar", "Santa Marta", "Montería"]
    for city in cities:
        if city.lower() in text.lower():
            return city
    return "Costa Caribe"


# ---------------------------------------------------------------------------
# Sync logic
# ---------------------------------------------------------------------------

async def process_post(post: dict, db) -> bool:
    """Classify, summarize and save one post. Returns True if saved, False if skipped."""
    existing = db.query(Opportunity).filter_by(source_url=post["source_url"]).first()
    if existing:
        return False

    text = post["text"]
    category, summary, title = await asyncio.gather(
        classify(text), summarize(text), generate_title(text)
    )

    opp = Opportunity(
        id=str(uuid.uuid4()),
        title=title,
        summary=summary,
        raw_content=text,
        image_url=post.get("image_url"),
        source_url=post["source_url"],
        category=category,
        city=post.get("city") or detect_city(text),
        published_at=post.get("published_at", datetime.now(timezone.utc).replace(tzinfo=None)),
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db.add(opp)
    db.commit()
    return True


async def sync_opportunities() -> dict:
    posts = await fetch_posts()
    db = SessionLocal()
    try:
        results = await asyncio.gather(*[process_post(p, db) for p in posts])
    finally:
        db.close()

    synced = sum(1 for r in results if r)
    skipped = len(results) - synced
    return {"synced": synced, "skipped": skipped}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    result = await sync_opportunities()
    print(f"✅ Sync inicial completado — {result}")
    yield


app = FastAPI(title="JuventudCosta API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/sync")
async def sync_endpoint():
    result = await sync_opportunities()
    return result


@app.get("/api/opportunities")
def list_opportunities(
    category: Optional[str] = Query(None),
    city: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
):
    db = SessionLocal()
    try:
        query = db.query(Opportunity)
        if category:
            query = query.filter(Opportunity.category == category.upper())
        if city:
            query = query.filter(Opportunity.city.ilike(f"%{city}%"))

        total = query.count()
        items = (
            query.order_by(Opportunity.published_at.desc())
            .offset((page - 1) * limit)
            .limit(limit)
            .all()
        )

        return {
            "data": [
                {
                    "id": o.id,
                    "title": o.title,
                    "summary": o.summary,
                    "image_url": o.image_url,
                    "source_url": o.source_url,
                    "category": o.category,
                    "city": o.city,
                    "published_at": o.published_at.isoformat() if o.published_at else None,
                }
                for o in items
            ],
            "total": total,
        }
    finally:
        db.close()


@app.get("/api/opportunities/{id}")
def get_opportunity(id: str):
    db = SessionLocal()
    try:
        opp = db.query(Opportunity).filter(Opportunity.id == id).first()
        if not opp:
            raise HTTPException(status_code=404, detail="Oportunidad no encontrada")
        return {
            "id": opp.id,
            "title": opp.title,
            "summary": opp.summary,
            "raw_content": opp.raw_content,
            "image_url": opp.image_url,
            "source_url": opp.source_url,
            "category": opp.category,
            "city": opp.city,
            "published_at": opp.published_at.isoformat() if opp.published_at else None,
            "created_at": opp.created_at.isoformat() if opp.created_at else None,
        }
    finally:
        db.close()


@app.get("/api/feed")
def get_feed(
    interests: Optional[str] = Query(None),
    city: Optional[str] = Query(None),
):
    db = SessionLocal()
    try:
        query = db.query(Opportunity)

        if interests:
            cats = [c.strip().upper() for c in interests.split(",") if c.strip()]
            if cats:
                query = query.filter(Opportunity.category.in_(cats))

        if city:
            query = query.filter(Opportunity.city.ilike(f"%{city}%"))

        items = (
            query.order_by(Opportunity.published_at.desc())
            .limit(20)
            .all()
        )

        return [
            {
                "id": o.id,
                "title": o.title,
                "summary": o.summary,
                "image_url": o.image_url,
                "source_url": o.source_url,
                "category": o.category,
                "city": o.city,
                "published_at": o.published_at.isoformat() if o.published_at else None,
            }
            for o in items
        ]
    finally:
        db.close()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=3000, reload=True)
