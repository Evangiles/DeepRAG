#!/usr/bin/env python3
"""
Teacher Trajectory 데이터 합성 (한국어 전용 LLM/포맷)

- deeprag/core/llm/model_ko.py 의 DeepRAGLLM_KO 사용
- deeprag/training/data_synthesis/utils_ko.py 의 TrajectoryFormatterKO 사용(표시용)
"""

import sys
sys.path.append('.')

import argparse
import logging

from deeprag.training.data_synthesis import TeacherTrajectoryGenerator
from deeprag.core.llm.model_ko import DeepRAGLLM_KO
from deeprag.training.data_synthesis.utils_ko import TrajectoryFormatterKO
from deeprag.configs import load_config
from deeprag.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='Teacher Trajectory 데이터 합성 (한국어 전용)')
    parser.add_argument('--config', type=str, help='설정 파일 경로')
    parser.add_argument('--num_samples', type=int, default=10, help='생성할 샘플 수')
    parser.add_argument('--output', type=str, default='./output/teacher_trajectories_ko.json', help='출력 파일 경로')
    parser.add_argument('--log_level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--use_vllm', action='store_true', default=True, help='vLLM 배치 모드 사용 (기본: True)')
    parser.add_argument('--batch_size', type=int, default=8, help='vLLM 배치 크기')
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("=== DeepRAG Teacher Trajectory (KO) 데이터 합성 ===")
    logger.info(f"샘플 수: {args.num_samples}")
    logger.info(f"출력 경로: {args.output}")
    logger.info(f"vLLM 모드: {args.use_vllm}")
    if args.use_vllm:
        logger.info(f"배치 크기: {args.batch_size}")

    try:
        # 설정 로드
        config = load_config(args.config)
        logger.info(f"설정 로드 완료: {config.model.base_model}")

        # Generator 생성 후 LLM 교체 (한국어 전용)
        generator = TeacherTrajectoryGenerator(config)
        generator.llm = DeepRAGLLM_KO(config, use_vllm=args.use_vllm)

        # 실행
        logger.info("Teacher Trajectory 생성 시작 (KO)…")
        if args.use_vllm:
            trajectories = generator.generate_trajectories_batch(
                num_samples=args.num_samples,
                batch_size=args.batch_size,
                output_path=args.output
            )
        else:
            trajectories = generator.generate_trajectories(
                num_samples=args.num_samples,
                output_path=args.output,
                auto_tune_budget=True
            )

        # 결과 분석/표시
        if trajectories:
            from deeprag.core.mdp.structures import Step
            sample = trajectories[0]
            trajectory_steps = [
                Step(q=step_dict['q'], docs=step_dict['docs'], a=step_dict['a'])
                for step_dict in sample.trajectory
            ]
            formatted = TrajectoryFormatterKO.format_for_training(
                sample.question, trajectory_steps
            )
            logger.info("=== 샘플 궤적 (KO 포맷) ===")
            logger.info("\n" + formatted)

        logger.info("✅ Teacher Trajectory (KO) 데이터 합성 완료!")

    except Exception as e:
        logger.error(f"❌ 데이터 합성 실패: {e}")
        import traceback
        logger.error(traceback.format_stack())
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()


