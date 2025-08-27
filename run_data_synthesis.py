#!/usr/bin/env python3
"""
Teacher Trajectory 데이터 합성 실행 스크립트
DESIGN_SPEC.md §10 실행 스캐폴딩
"""

import sys
sys.path.append('.')

import argparse
import logging
from pathlib import Path

from deeprag.training.data_synthesis import TeacherTrajectoryGenerator
from deeprag.training.data_synthesis.utils import TrajectoryFormatter
from deeprag.configs import load_config
from deeprag.utils import setup_logging

def main():
    parser = argparse.ArgumentParser(description='Teacher Trajectory 데이터 합성')
    parser.add_argument('--config', type=str, help='설정 파일 경로')
    parser.add_argument('--num_samples', type=int, default=10, help='생성할 샘플 수')
    parser.add_argument('--output', type=str, default='./output/teacher_trajectories.json', help='출력 파일 경로')
    parser.add_argument('--log_level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--use_vllm', action='store_true', default=True, help='vLLM 배치 모드 사용 (기본: True)')
    parser.add_argument('--batch_size', type=int, default=8, help='vLLM 배치 크기')
    parser.add_argument('--debug_level', type=str, default='DETAILED', 
                       choices=['BASIC', 'DETAILED', 'VERBOSE'], 
                       help='디버깅 상세도: BASIC(기본), DETAILED(중요단계), VERBOSE(모든단계)')
    
    args = parser.parse_args()
    
    # 로깅 설정
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("=== DeepRAG Teacher Trajectory 데이터 합성 (vLLM + 상세 디버깅) ===")
    logger.info(f"샘플 수: {args.num_samples}")
    logger.info(f"출력 경로: {args.output}")
    logger.info(f"vLLM 모드: {args.use_vllm}")
    logger.info(f"디버깅 레벨: {args.debug_level}")
    if args.use_vllm:
        logger.info(f"배치 크기: {args.batch_size}")
    
    try:
        # 설정 로드
        config = load_config(args.config)
        logger.info(f"설정 로드 완료: {config.model.base_model}")
        
        # Generator 초기화
        generator = TeacherTrajectoryGenerator(config)
        
        # Trajectory 생성 (vLLM 배치 모드 적용)
        logger.info("Teacher Trajectory 생성 시작...")
        if args.use_vllm:
            logger.info("vLLM 배치 모드로 고속 데이터 합성 진행")
            trajectories = generator.generate_trajectories_batch(
                num_samples=args.num_samples,
                batch_size=args.batch_size,
                output_path=args.output
            )
        else:
            logger.info("일반 모드로 데이터 합성 진행")
            trajectories = generator.generate_trajectories(
                num_samples=args.num_samples,
                output_path=args.output,
                auto_tune_budget=True
            )
        
        # 결과 분석
        if trajectories:
            stats = generator.get_statistics(trajectories)
            logger.info("=== 생성 결과 분석 ===")
            logger.info(f"총 궤적 수: {stats['total_count']}")
            logger.info(f"성공 궤적 수: {stats['successful_count']}")
            logger.info(f"성공률: {stats['success_rate']:.1%}")
            logger.info(f"평균 검색 횟수: {stats['avg_retrievals']:.1f}")
            logger.info(f"평균 스텝 수: {stats['avg_steps']:.1f}")
            logger.info(f"평균 보상: {stats['avg_reward']:.2f}")
            
            # 분포 출력
            logger.info("검색 횟수 분포:")
            for retrieval_count, count in stats['retrieval_distribution'].items():
                logger.info(f"  {retrieval_count}회: {count}개")
            
            logger.info("스텝 수 분포:")  
            for step_count, count in stats['step_distribution'].items():
                logger.info(f"  {step_count}스텝: {count}개")
            
            # 샘플 궤적 출력
            if trajectories:
                logger.info("=== 샘플 궤적 ===")
                sample = trajectories[0]
                from deeprag.core.mdp.structures import Step
                
                # Dict를 Step으로 변환
                trajectory_steps = [
                    Step(q=step_dict['q'], docs=step_dict['docs'], a=step_dict['a'])
                    for step_dict in sample.trajectory
                ]
                
                formatted = TrajectoryFormatter.format_for_display(
                    sample.question, trajectory_steps, sample.final_answer
                )
                logger.info(f"\n{formatted}")
        
        logger.info("✅ Teacher Trajectory 데이터 합성 완료!")
        
    except Exception as e:
        logger.error(f"❌ 데이터 합성 실패: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()