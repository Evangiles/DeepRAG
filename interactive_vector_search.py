#!/usr/bin/env python3
"""
BGE-M3 벡터 DB 인터랙티브 검색 디버깅 도구

특징:
- 통합 벡터 DB 또는 도메인별 검색 지원
- 유사도 점수 및 메타데이터 표시
- 실시간 질의응답 인터페이스
- 검색 결과 상세 분석

Usage:
    python src/evaluation/interactive_vector_search.py --mode unified
    python src/evaluation/interactive_vector_search.py --mode domain --domain law
"""

import json
import gzip
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import faiss
from sentence_transformers import SentenceTransformer
from datetime import datetime
import sys

class VectorSearchDebugger:
    """벡터 DB 인터랙티브 검색 및 디버깅 클래스"""
    
    def __init__(self, vector_db_dir: str = "data/vector_db", chunks_dir: str = "data/processed/wikipedia_chunks"):
        """
        Args:
            vector_db_dir: 벡터 DB 디렉토리 경로
            chunks_dir: 원본 청크 데이터 디렉토리 경로
        """
        self.vector_db_dir = Path(vector_db_dir)
        self.chunks_dir = Path(chunks_dir)
        self.model = None
        self.index = None
        self.metadata = None
        self.config = None
        self.device = None
        self.chunks_data = {}  # 도메인별 원본 청크 데이터
        
    def load_model(self, model_name: str = "BAAI/bge-m3"):
        """BGE-M3 모델 로드"""
        print(f"🚀 BGE-M3 모델 로드 중: {model_name}")
        
        try:
            self.model = SentenceTransformer(model_name)
            
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                self.device = "cuda"
                print(f"   ✅ GPU 모드: {torch.cuda.get_device_name()}")
            else:
                self.device = "cpu"
                print(f"   ✅ CPU 모드")
                
        except Exception as e:
            print(f"❌ 모델 로드 실패: {e}")
            raise
    
    def load_vector_db(self, mode: str = "unified", domain: str = None, custom_path: str = None):
        """벡터 DB 로드"""
        if custom_path:
            db_path = Path(custom_path)
            print(f"📂 커스텀 벡터 DB 로드 중: {db_path}")
        elif mode == "unified":
            db_path = Path("data/vectordb/unified")
            print(f"📂 통합 벡터 DB 로드 중: {db_path}")
        elif mode == "domain" and domain:
            db_path = Path(f"data/vectordb/{domain}")
            print(f"📂 {domain} 도메인 벡터 DB 로드 중: {db_path}")
        else:
            raise ValueError("mode는 'unified' 또는 'domain'이어야 하며, domain 모드시 domain 지정 필요")
        
        try:
            # 1. 메타데이터 로드 (설정 정보 포함)
            metadata_file = db_path / "metadata.json"
            with open(metadata_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            
            unified_info = self.config.get('unified_db_info', {})
            print(f"   📊 총 벡터 수: {unified_info.get('total_vectors', 'Unknown'):,}개")
            print(f"   📏 임베딩 차원: {unified_info.get('embedding_dimension', 'Unknown')}차원")
            
            # 2. FAISS 인덱스 로드
            index_file = db_path / "faiss_index.bin"
            self.index = faiss.read_index(str(index_file))
            print(f"   ✅ FAISS 인덱스 로드 완료: {self.index.ntotal:,}개 벡터")
            
            # 3. 청크 데이터 로드 (메타데이터 역할)
            chunks_file = db_path / "chunks_data.json"
            with open(chunks_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            print(f"   ✅ 청크 데이터 로드 완료: {len(self.metadata):,}개 항목")
            
            # 도메인 정보 출력
            source_stats = self.config.get('source_databases', {})
            if 'wikipedia' in source_stats and 'law' in source_stats:
                print(f"   🏷️ Wikipedia: {source_stats['wikipedia']['vector_count']:,}개")
                print(f"   🏛️ Law: {source_stats['law']['vector_count']:,}개")
                
                # 도메인별 분포 확인
                domains = set()
                for chunk in self.metadata:
                    domain = chunk.get('domain')
                    if domain:
                        domains.add(domain)
                
                domains_list = sorted(list(domains))
                print(f"   🏷️ 발견된 도메인: {', '.join(domains_list)}")
                        
        except Exception as e:
            print(f"❌ 벡터 DB 로드 실패: {e}")
            raise
    
    
    def get_chunk_text(self, meta: Dict) -> str:
        """메타데이터에서 실제 텍스트 내용 가져오기"""
        # 통합 DB에서는 청크 데이터에 직접 텍스트가 포함됨
        if 'content' in meta and meta['content']:
            return meta['content']
        elif 'text' in meta and meta['text']:
            return meta['text']
        
        return '텍스트를 찾을 수 없음'
    
    def encode_query(self, query: str) -> np.ndarray:
        """질의 텍스트를 임베딩으로 변환"""
        try:
            embedding = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                device=self.device
            )
            return embedding[0]
            
        except Exception as e:
            print(f"❌ 질의 임베딩 실패: {e}")
            return None
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """벡터 검색 수행"""
        print(f"\n🔍 검색 질의: '{query}'")
        print(f"📊 상위 {top_k}개 결과 검색 중...")
        
        # 질의 임베딩
        query_embedding = self.encode_query(query)
        if query_embedding is None:
            return []
        
        # FAISS 검색
        try:
            scores, indices = self.index.search(
                query_embedding.reshape(1, -1).astype(np.float32), 
                top_k
            )
            
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                score = float(scores[0][i])
                
                if idx >= 0 and idx < len(self.metadata):
                    result = {
                        'rank': i + 1,
                        'index': int(idx),
                        'score': score,
                        'metadata': self.metadata[idx].copy()
                    }
                    results.append(result)
            
            # FAISS가 이미 높은 점수 순으로 정렬해서 반환하므로 추가 정렬 불필요
            
            return results
            
        except Exception as e:
            print(f"❌ 검색 실패: {e}")
            return []
    
    def format_result(self, result: Dict, debugger_instance) -> str:
        """검색 결과 포맷팅"""
        meta = result['metadata']
        
        # 기본 정보
        lines = []
        lines.append(f"🏆 순위: {result['rank']}")
        lines.append(f"📊 유사도: {result['score']:.4f}")
        lines.append(f"📍 인덱스: {result['index']}")
        
        # 소스별 정보
        source_db = meta.get('source_db', 'unknown')
        if source_db == 'wikipedia':
            lines.append(f"📚 소스: Wikipedia")
            lines.append(f"🏷️ 도메인: {meta.get('domain', 'Unknown')}")
            if 'source_title' in meta:
                lines.append(f"📄 문서: {meta['source_title']}")
            elif 'title' in meta:
                lines.append(f"📄 문서: {meta['title']}")
        
        elif source_db == 'law':
            lines.append(f"🏛️ 소스: Law")
            if 'law_name' in meta:
                lines.append(f"📋 법령: {meta['law_name']}")
            if 'article_title' in meta:
                lines.append(f"📜 조항: {meta['article_title']}")
            elif 'title' in meta:
                lines.append(f"📜 조항: {meta['title']}")
        else:
            lines.append(f"❓ 소스: {source_db}")
            if 'domain' in meta:
                lines.append(f"🏷️ 도메인: {meta['domain']}")
        
        # 텍스트 정보
        text_content = debugger_instance.get_chunk_text(meta)
        if len(text_content) > 500:
            text_preview = text_content[:500] + "..."
        else:
            text_preview = text_content
            
        lines.append(f"📝 글자 수: {len(text_content):,}자")
        lines.append(f"📜 내용:\n{text_preview}")
        
        return "\n".join(lines)
    
    def print_search_results(self, results: List[Dict]):
        """검색 결과 출력"""
        if not results:
            print("❌ 검색 결과가 없습니다.")
            return
        
        print(f"\n📋 검색 결과 ({len(results)}개):")
        print("=" * 120)
        
        for i, result in enumerate(results):
            print(f"\n{self.format_result(result, self)}")
            if i < len(results) - 1:
                print("-" * 120)
    
    def analyze_domains(self, results: List[Dict]):
        """소스별/도메인별 결과 분석"""
        source_counts = {}
        domain_counts = {}
        
        for result in results:
            meta = result['metadata']
            source_db = meta.get('source_db', 'unknown')
            domain = meta.get('domain', 'unknown')
            
            source_counts[source_db] = source_counts.get(source_db, 0) + 1
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
        
        if source_counts:
            print(f"\n📊 소스별 결과 분포:")
            for source, count in sorted(source_counts.items()):
                emoji = "📚" if source == "wikipedia" else "🏛️" if source == "law" else "❓"
                print(f"   {emoji} {source}: {count}개")
        
        if domain_counts:
            print(f"\n🏷️ 도메인별 결과 분포:")
            for domain, count in sorted(domain_counts.items()):
                print(f"   • {domain}: {count}개")
    
    def interactive_search(self):
        """인터랙티브 검색 모드"""
        print("\n🎯 인터랙티브 벡터 검색 모드")
        print("=" * 60)
        print("💡 사용법:")
        print("   - 검색할 질의를 입력하세요")
        print("   - 'quit' 또는 'exit'로 종료")
        print("   - 'stats'로 DB 통계 확인")
        print("   - 'help'로 도움말")
        print("=" * 60)
        
        while True:
            try:
                query = input("\n🔍 검색 질의: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 검색을 종료합니다.")
                    break
                
                if query.lower() == 'stats':
                    self.print_statistics()
                    continue
                
                if query.lower() == 'help':
                    self.print_help()
                    continue
                
                # 검색 수행
                results = self.search(query, top_k=5)
                
                # 결과 출력
                self.print_search_results(results)
                
                # 도메인 분석
                self.analyze_domains(results)
                
            except KeyboardInterrupt:
                print("\n👋 검색을 종료합니다.")
                break
            except Exception as e:
                print(f"❌ 오류 발생: {e}")
    
    def print_statistics(self):
        """DB 통계 정보 출력"""
        print("\n📊 벡터 DB 통계:")
        print("=" * 40)
        
        if self.config:
            print(f"총 벡터 수: {self.config.get('total_vectors', 'Unknown'):,}개")
            print(f"임베딩 차원: {self.config.get('embedding_dim', 'Unknown')}차원")
            print(f"모델: {self.config.get('model_name', 'Unknown')}")
            
            if self.config.get('type') == 'unified':
                print(f"모드: 통합 벡터 DB")
                if 'domains' in self.config:
                    print(f"포함 도메인: {', '.join(self.config['domains'])}")
            else:
                print(f"모드: 단일 도메인 ({self.config.get('domain', 'Unknown')})")
        
        if self.index:
            print(f"인덱스 벡터 수: {self.index.ntotal:,}개")
        
        if self.metadata:
            print(f"메타데이터 항목: {len(self.metadata):,}개")
    
    def print_help(self):
        """도움말 출력"""
        print("\n💡 사용 가능한 명령어:")
        print("=" * 40)
        print("• 텍스트 입력: 벡터 검색 수행")
        print("• stats: DB 통계 정보 확인")
        print("• help: 이 도움말 표시")
        print("• quit/exit/q: 프로그램 종료")
        print("\n🔍 검색 팁:")
        print("• 구체적인 키워드 사용")
        print("• 문맥이 있는 자연어 질의")
        print("• 도메인별 전문 용어 활용")

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description="벡터 DB 인터랙티브 검색 디버깅")
    parser.add_argument('--mode', type=str, choices=['unified', 'domain'], default='unified',
                       help="검색 모드 (unified: 통합 DB, domain: 도메인별 DB)")
    parser.add_argument('--domain', type=str, choices=['law', 'finance', 'it', 'security'],
                       help="도메인 모드일 때 검색할 도메인")
    parser.add_argument('--vector-db-dir', type=str, default="data/vector_db",
                       help="벡터 DB 디렉토리 경로")
    parser.add_argument('--custom-path', type=str,
                       help="커스텀 벡터 DB 경로 (unified_deduped 등)")
    parser.add_argument('--model', type=str, default="BAAI/bge-m3",
                       help="사용할 임베딩 모델")
    
    args = parser.parse_args()
    
    if args.mode == 'domain' and not args.domain:
        print("❌ domain 모드 사용시 --domain 옵션을 지정해주세요")
        return
    
    print("🚀 벡터 DB 인터랙티브 검색 디버깅 도구")
    print("=" * 60)
    
    try:
        # 디버거 초기화
        debugger = VectorSearchDebugger(args.vector_db_dir)
        
        # 모델 로드
        debugger.load_model(args.model)
        
        # 벡터 DB 로드
        if args.custom_path:
            debugger.load_vector_db(custom_path=args.custom_path)
        else:
            debugger.load_vector_db(args.mode, args.domain)
        
        # 인터랙티브 검색 시작
        debugger.interactive_search()
        
    except Exception as e:
        print(f"❌ 초기화 실패: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()