from sqlalchemy import Column, String, Text, Date, ForeignKey
from .database import Base

class Statute(Base):
    __tablename__ = "statutes"

    id = Column(String, primary_key=True, index=True)
    title = Column(String, index=True)
    chapter = Column(String)
    section = Column(String)
    content = Column(Text)
    effective_date = Column(Date)
    jurisdiction = Column(String)

class Case(Base):
    __tablename__ = "cases"

    id = Column(String, primary_key=True, index=True)
    case_number = Column(String, index=True)
    court = Column(String)
    judgment_date = Column(Date)
    facts = Column(Text)
    reasoning = Column(Text)
    decision = Column(Text)
    # Vector_Embedding will be managed largely by pgvector extension and LlamaIndex.
    # LlamaIndex will create its own tables for similarity search (e.g., data_cases)
    # This class tracks the raw case metadata.

class Citation(Base):
    __tablename__ = "citations"

    id = Column(String, primary_key=True, index=True)
    statute_id = Column(String, ForeignKey("statutes.id"))
    case_id = Column(String, ForeignKey("cases.id"))
