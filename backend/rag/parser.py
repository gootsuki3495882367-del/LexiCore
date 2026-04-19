import re
from typing import Dict

class HierarchicalParser:
    """
    法律层级解析器 (Hierarchical Parser).
    Parses legal structural strings into formal multi-level metadata.
    Example: 
      Input: "第三编 合同" 
      Output: {"编": "第三编", "编名": "合同"}
    """
    
    def __init__(self):
        # Match standard Chinese legal structures: 编, 章, 节, 条, 款
        self.pattern = re.compile(r"^(第[一二三四五六七八九十百千万]+[编章节部条款])[\s、]*(.*)$")
    
    def parse(self, text: str) -> Dict[str, str]:
        if not text:
            return {}
            
        text = text.strip()
        match = self.pattern.match(text)
        
        result = {}
        if match:
            level = match.group(1) # e.g. "第三编"
            name = match.group(2)  # e.g. "合同"
            
            # Determine hierarchy type based on the last character of the level string
            hierarchy_type = level[-1] # '编', '章', '节', '部'
            
            result[hierarchy_type] = level
            if name:
                result[f"{hierarchy_type}名"] = name
        else:
            # Fallback if it doesn't match standard patterns
            result["_raw"] = text
            
        return result

    def get_context_string(self, chapter: str, section: str) -> str:
        """
        Produce a highly dense semantic context string combining structural elements.
        This provides better keyword hits for BM25 and context for Semantic Search.
        """
        chapter_parsed = self.parse(chapter)
        
        parts = []
        if "编" in chapter_parsed:
            parts.append(f"【{chapter_parsed['编']}】")
            if "编名" in chapter_parsed:
                parts.append(f"所属体系：{chapter_parsed['编名']}")
        elif "章" in chapter_parsed:
            parts.append(f"【{chapter_parsed['章']}】")
            if "章名" in chapter_parsed:
                parts.append(f"所属章节：{chapter_parsed['章名']}")
        else:
            if chapter:
                parts.append(f"章节：{chapter}")
                
        if section:
            parts.append(f"条目：{section}")
            
        return " ".join(parts)
