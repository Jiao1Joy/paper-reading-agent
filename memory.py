import json
from datetime import datetime
from sqlalchemy import create_engine, Column, String, Text, DateTime, Integer
from sqlalchemy.orm import sessionmaker, declarative_base
from config import DATABASE_URL

Base = declarative_base()


class Paper(Base):
    __tablename__ = "papers"
    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(500), default="Unknown")
    authors = Column(String(500), default="Unknown")
    abstract = Column(Text, default="")
    sections_json = Column(Text, default="{}")
    full_text = Column(Text, default="")
    source = Column(String(50), default="pdf")
    arxiv_id = Column(String(100), nullable=True)
    file_path = Column(String(500), nullable=True)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


class Note(Base):
    __tablename__ = "notes"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(Integer, nullable=False)
    content = Column(Text, default="")
    note_type = Column(String(50), default="user_note")
    created_at = Column(DateTime, default=datetime.utcnow)


class ShortTermMemory:
    """Conversation buffer with size-aware trimming."""

    def __init__(self, max_messages=20):
        self.messages = []
        self.max_messages = max_messages

    def add(self, role, content):
        self.messages.append({"role": role, "content": content})
        self._trim()

    def _trim(self):
        while len(self.messages) > self.max_messages:
            self.messages.pop(0)

    def get_context(self, system_prompt=None):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(self.messages[-15:])
        return msgs

    def clear(self):
        self.messages = []


class LongTermMemory:
    """SQLite-backed persistent storage for papers, notes, and summaries."""

    def __init__(self):
        self.engine = create_engine(DATABASE_URL, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    # ── Paper CRUD ────────────────────────────────

    def add_paper(self, title, authors, abstract, sections, full_text,
                  source="pdf", arxiv_id=None, file_path=None, chunk_count=0):
        session = self.Session()
        paper = Paper(
            title=title or "Unknown",
            authors=authors or "Unknown",
            abstract=abstract or "",
            sections_json=json.dumps(sections or {}, ensure_ascii=False),
            full_text=full_text or "",
            source=source,
            arxiv_id=arxiv_id,
            file_path=file_path,
            chunk_count=chunk_count,
        )
        session.add(paper)
        session.commit()
        pid = paper.id
        session.close()
        return pid

    def update_paper(self, paper_id, **kwargs):
        session = self.Session()
        session.query(Paper).filter_by(id=paper_id).update(kwargs)
        session.commit()
        session.close()

    def get_paper(self, paper_id):
        session = self.Session()
        paper = session.query(Paper).filter_by(id=paper_id).first()
        session.close()
        return paper

    def get_all_papers(self):
        session = self.Session()
        papers = session.query(Paper).order_by(Paper.created_at.desc()).all()
        result = [{
            "id": p.id,
            "title": p.title,
            "authors": p.authors,
            "abstract": (p.abstract or "")[:200],
            "source": p.source,
            "chunk_count": p.chunk_count,
            "created_at": p.created_at.isoformat() if p.created_at else "",
        } for p in papers]
        session.close()
        return result

    def delete_paper(self, paper_id):
        session = self.Session()
        session.query(Paper).filter_by(id=paper_id).delete()
        session.query(Note).filter_by(paper_id=paper_id).delete()
        session.commit()
        session.close()

    # ── Notes ─────────────────────────────────────

    def add_note(self, paper_id, content, note_type="user_note"):
        session = self.Session()
        note = Note(paper_id=paper_id, content=content, note_type=note_type)
        session.add(note)
        session.commit()
        session.close()

    def get_notes(self, paper_id):
        session = self.Session()
        notes = session.query(Note).filter_by(paper_id=paper_id) \
            .order_by(Note.created_at.desc()).all()
        session.close()
        return notes

    def search_papers(self, keyword):
        session = self.Session()
        papers = session.query(Paper).filter(
            (Paper.title.contains(keyword)) | (Paper.abstract.contains(keyword))
        ).all()
        session.close()
        return papers


# Singleton
short_term = ShortTermMemory()
long_term = LongTermMemory()
