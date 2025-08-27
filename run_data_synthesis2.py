#!/usr/bin/env python3
"""
Teacher Trajectory 데이터 합성 (4지선다형 MC 전용 LLM 사용)

- deeprag/core/llm/model2.py 의 DeepRAGLLM_MC 사용
- 질문에 선택지(있을 경우)를 주입하여 모든 단계에서 노출
"""

import sys
sys.path.append('.')

import argparse
import logging

from deeprag.training.data_synthesis import TeacherTrajectoryGenerator
from deeprag.core.llm.model2 import DeepRAGLLM_MC
from deeprag.configs import load_config
from deeprag.utils import setup_logging


def format_question_with_options(question: str, options) -> str:
    """질문 문자열에 4지선다 선택지를 주입."""
    if not options:
        return question
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lines = [question, "선택지:"]
    for i, opt in enumerate(options):
        if i >= 26:
            break
        lines.append(f"({labels[i]}) {opt}")
    return "\n".join(lines)


def inject_options_into_loaded_data(generator: TeacherTrajectoryGenerator):
    """generator.qa_data 의 question 필드에 선택지를 주입."""
    if not hasattr(generator, 'qa_data') or not generator.qa_data:
        return
    for sample in generator.qa_data:
        q = sample.get('question', '')
        options = sample.get('options', [])
        sample['question'] = format_question_with_options(q, options)


def main():
    parser = argparse.ArgumentParser(description='Teacher Trajectory (MC) 데이터 합성')
    parser.add_argument('--config', type=str, help='설정 파일 경로')
    parser.add_argument('--num_samples', type=int, default=10, help='생성할 샘플 수')
    parser.add_argument('--output', type=str, default='./output/teacher_trajectories_mc.json', help='출력 파일 경로')
    parser.add_argument('--log_level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--use_vllm', action='store_true', default=True, help='vLLM 배치 모드 사용 (기본: True)')
    parser.add_argument('--batch_size', type=int, default=8, help='vLLM 배치 크기')
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("=== DeepRAG Teacher Trajectory (MC) 데이터 합성 ===")
    logger.info(f"샘플 수: {args.num_samples}")
    logger.info(f"출력 경로: {args.output}")
    logger.info(f"vLLM 모드: {args.use_vllm}")
    if args.use_vllm:
        logger.info(f"배치 크기: {args.batch_size}")

    try:
        # 설정 로드
        config = load_config(args.config)
        logger.info(f"설정 로드 완료: {config.model.base_model}")

        # Generator 생성 후 LLM 교체 (MC 전용)
        generator = TeacherTrajectoryGenerator(config)
        generator.llm = DeepRAGLLM_MC(config, use_vllm=args.use_vllm)

        # initialize()를 먼저 실행하여 QA 데이터 로드 → 질문에 선택지 주입
        generator.initialize()
        inject_options_into_loaded_data(generator)

        # Trajectory 생성
        logger.info("Teacher Trajectory 생성 시작 (MC)…")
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

        # 결과 분석/출력 (기존 스크립트와 동일 형식 유지)
        if trajectories:
            stats = generator.get_statistics(trajectories)
            logger.info("=== 생성 결과 분석 ===")
            logger.info(f"총 궤적 수: {stats.get('total_count', 0)}")
            logger.info(f"성공 궤적 수: {stats.get('successful_count', 0)}")
            sr = stats.get('success_rate', 0)
            logger.info(f"성공률: {sr:.1%}" if isinstance(sr, float) else f"성공률: {sr}")
            ar = stats.get('avg_retrievals', 0)
            logger.info(f"평균 검색 횟수: {ar:.1f}" if isinstance(ar, (int, float)) else f"평균 검색 횟수: {ar}")
            ast = stats.get('avg_steps', 0)
            logger.info(f"평균 스텝 수: {ast:.1f}" if isinstance(ast, (int, float)) else f"평균 스텝 수: {ast}")

        logger.info("✅ Teacher Trajectory (MC) 데이터 합성 완료!")

    except Exception as e:
        logger.error(f"❌ 데이터 합성 실패: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()


