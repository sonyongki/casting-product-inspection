from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parents[1]


st.set_page_config(page_title="Casting Defect Inspection", layout="wide")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class DatasetPaths(NamedTuple):
    train_dir: Path
    test_dir: Path


def get_dataset_paths() -> DatasetPaths:
    data_root = PROJECT_ROOT / "data" / "raw" / "casting_product" / "casting_data" / "casting_data"
    return DatasetPaths(train_dir=data_root / "train", test_dir=data_root / "test")


def count_images_by_split() -> list[dict[str, object]]:
    paths = get_dataset_paths()
    rows: list[dict[str, object]] = []
    for split, split_dir in [("train", paths.train_dir), ("test", paths.test_dir)]:
        if not split_dir.exists():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            count = sum(1 for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            rows.append({"split": split, "class": class_dir.name, "count": count})
    return rows


@st.cache_data
def load_counts() -> pd.DataFrame:
    return pd.DataFrame(count_images_by_split())


@st.cache_data
def load_predictions() -> pd.DataFrame | None:
    path = PROJECT_ROOT / "reports" / "predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_metrics() -> dict | None:
    path = PROJECT_ROOT / "reports" / "metrics.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_ensemble_predictions() -> pd.DataFrame | None:
    path = PROJECT_ROOT / "reports" / "ensemble_predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_ensemble_metrics() -> dict | None:
    path = PROJECT_ROOT / "reports" / "ensemble_metrics.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_json_report(filename: str) -> list[dict] | dict | None:
    path = PROJECT_ROOT / "reports" / filename
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def build_image_statistics(max_images_per_class_split: int | None = None) -> pd.DataFrame:
    paths = get_dataset_paths()
    rows: list[dict[str, object]] = []
    for split_name, split_dir in [("train", paths.train_dir), ("test", paths.test_dir)]:
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            image_paths = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            if max_images_per_class_split is not None:
                image_paths = image_paths[:max_images_per_class_split]
            for path in image_paths:
                try:
                    with Image.open(path) as image:
                        rgb = image.convert("RGB")
                        gray = rgb.convert("L")
                        edges = gray.filter(ImageFilter.FIND_EDGES)
                        gray_stat = ImageStat.Stat(gray)
                        edge_stat = ImageStat.Stat(edges)
                        channel_stat = ImageStat.Stat(rgb)
                        rows.append(
                            {
                                "split": split_name,
                                "class": class_dir.name,
                                "path": str(path),
                                "width": rgb.width,
                                "height": rgb.height,
                                "brightness": float(gray_stat.mean[0]),
                                "contrast": float(gray_stat.stddev[0]),
                                "edge_strength": float(edge_stat.mean[0]),
                                "red_mean": float(channel_stat.mean[0]),
                                "green_mean": float(channel_stat.mean[1]),
                                "blue_mean": float(channel_stat.mean[2]),
                            }
                        )
                except Exception as exc:
                    rows.append(
                        {
                            "split": split_name,
                            "class": class_dir.name,
                            "path": str(path),
                            "error": str(exc),
                        }
                    )
    return pd.DataFrame(rows)


def show_image_grid(paths: list[Path | str], caption_prefix: str, limit: int = 12) -> None:
    selected = [Path(p) for p in paths[:limit]]
    if not selected:
        st.info("표시할 이미지가 없습니다.")
        return

    cols = st.columns(4)
    for idx, path in enumerate(selected):
        with cols[idx % 4]:
            st.image(str(path), caption=f"{caption_prefix}: {path.name}", use_container_width=True)


def metrics_to_row(name: str, metrics: dict | None) -> dict[str, object] | None:
    if metrics is None:
        return None
    return {
        "result": name,
        "accuracy": metrics.get("accuracy"),
        "precision_defect": metrics.get("precision_defect"),
        "recall_defect": metrics.get("recall_defect"),
        "f1_defect": metrics.get("f1_defect"),
        "roc_auc_defect": metrics.get("roc_auc_defect"),
    }


def build_experiment_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    simple_history = load_json_report("simple_cnn_training_history.json") or []
    resnet_history = load_json_report("resnet18_training_history.json") or []

    if simple_history:
        best_simple = max(simple_history, key=lambda row: row.get("val_acc", 0))
        rows.append(
            {
                "experiment": "Simple CNN",
                "method": "작은 CNN을 처음부터 학습",
                "epochs": len(simple_history),
                "best_val_acc": best_simple.get("val_acc"),
                "best_epoch": best_simple.get("epoch"),
                "test_accuracy": None,
                "defect_recall": None,
                "roc_auc": None,
            }
        )
    if resnet_history:
        best_resnet = max(resnet_history, key=lambda row: row.get("val_acc", 0))
        single_metrics = load_metrics()
        rows.append(
            {
                "experiment": "ResNet18 Transfer Learning",
                "method": "ImageNet 사전학습 모델을 주조 이미지에 맞게 재학습",
                "epochs": len(resnet_history),
                "best_val_acc": best_resnet.get("val_acc"),
                "best_epoch": best_resnet.get("epoch"),
                "test_accuracy": single_metrics.get("accuracy") if single_metrics else None,
                "defect_recall": single_metrics.get("recall_defect") if single_metrics else None,
                "roc_auc": single_metrics.get("roc_auc_defect") if single_metrics else None,
            }
        )

    ensemble_metrics = load_ensemble_metrics()
    if ensemble_metrics:
        rows.append(
            {
                "experiment": "Simple CNN + ResNet18 Ensemble",
                "method": "두 모델의 불량 확률 평균",
                "epochs": "5 + 3",
                "best_val_acc": None,
                "best_epoch": None,
                "test_accuracy": ensemble_metrics.get("accuracy"),
                "defect_recall": ensemble_metrics.get("recall_defect"),
                "roc_auc": ensemble_metrics.get("roc_auc_defect"),
            }
        )
    return pd.DataFrame(rows)


def two_proportion_z_test(success_a: int, total_a: int, success_b: int, total_b: int) -> tuple[float, float]:
    pooled = (success_a + success_b) / (total_a + total_b)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / total_a + 1 / total_b))
    if standard_error == 0:
        return 0.0, 1.0
    z_score = (success_a / total_a - success_b / total_b) / standard_error
    p_value = math.erfc(abs(z_score) / math.sqrt(2))
    return z_score, p_value


def render_training_curves() -> None:
    histories = []
    for filename, label in [
        ("simple_cnn_training_history.json", "simple_cnn"),
        ("resnet18_training_history.json", "resnet18"),
    ]:
        history = load_json_report(filename)
        if isinstance(history, list):
            frame = pd.DataFrame(history)
            if not frame.empty:
                frame["model"] = label
                histories.append(frame)
    if not histories:
        st.info("학습 history가 없습니다.")
        return
    history_df = pd.concat(histories, ignore_index=True)
    st.line_chart(history_df, x="epoch", y="val_acc", color="model")
    st.dataframe(history_df, use_container_width=True)


def tab_experiment_results() -> None:
    st.header("탭1. 실험 결과")
    st.write(
        "지금까지 시도한 방법론을 하나의 실험 테이블로 정리했습니다. "
        "이 데이터는 이미지 분류 문제라 최종 평가는 테스트셋 715장 기준입니다."
    )

    single_metrics = load_metrics()
    ensemble_metrics = load_ensemble_metrics()
    predictions = load_predictions()
    ensemble_predictions = load_ensemble_predictions()

    if single_metrics is None or ensemble_metrics is None or predictions is None or ensemble_predictions is None:
        st.warning("필요한 평가 산출물이 없습니다. 학습/평가 스크립트를 먼저 실행하세요.")
        return

    st.subheader("핵심 성능 요약")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Ensemble Accuracy", f"{ensemble_metrics['accuracy']:.3f}", delta=f"+{ensemble_metrics['accuracy'] - single_metrics['accuracy']:.3f}")
    col2.metric("Defect Precision", f"{ensemble_metrics['precision_defect']:.3f}")
    col3.metric("Defect Recall", f"{ensemble_metrics['recall_defect']:.3f}")
    col4.metric("Defect F1", f"{ensemble_metrics['f1_defect']:.3f}")
    col5.metric("ROC-AUC", f"{ensemble_metrics['roc_auc_defect']:.4f}")

    st.subheader("실험 테이블")
    experiment_df = build_experiment_table()
    comparison_rows = [
        metrics_to_row("single_best_model", single_metrics),
        metrics_to_row("ensemble", ensemble_metrics),
    ]
    st.dataframe(experiment_df, use_container_width=True)
    st.dataframe(pd.DataFrame([row for row in comparison_rows if row]), use_container_width=True)

    st.subheader("통계 검증")
    single_correct = int(predictions["is_correct"].sum())
    ensemble_correct = int(ensemble_predictions["is_correct"].sum())
    total = len(ensemble_predictions)
    z_score, p_value = two_proportion_z_test(ensemble_correct, total, single_correct, total)
    st.write(
        f"단일 모델은 {single_correct}/{total}개, 앙상블은 {ensemble_correct}/{total}개를 맞혔습니다. "
        f"두 정확도 차이에 대한 2-proportion z-test 결과 z={z_score:.3f}, p={p_value:.4f}입니다."
    )
    if p_value < 0.05:
        st.success("p < 0.05이므로, 단순한 우연이라고 보기 어려운 차이로 해석할 수 있습니다.")
    else:
        st.info("p >= 0.05이므로, 현재 테스트셋 크기에서는 통계적으로 확실한 차이라고 말하기는 어렵습니다.")

    st.subheader("학습 곡선")
    render_training_curves()

    st.subheader("방법론 해석")
    st.markdown(
        """
        - **Simple CNN**: 구조가 작아 빠르게 학습되지만, 이미지의 복잡한 질감과 작은 결함을 포착하는 능력은 제한적입니다.
        - **ResNet18 전이학습**: 이미 일반 이미지에서 선, 모서리, 질감 패턴을 배운 모델이라 적은 epoch에도 높은 성능을 보였습니다.
        - **앙상블**: 두 모델의 확률을 평균내면서 개별 모델의 확신 편향을 완화했습니다. 최종적으로 false positive가 줄어 전체 정확도가 개선되었습니다.
        - **주의점**: 성능이 매우 높기 때문에 데이터 split이 쉬운지, 비슷한 이미지가 train/test에 함께 있는지 추가 점검이 필요합니다.
        """
    )

    st.subheader("향후 추가 실험")
    st.markdown(
        """
        - 더 어려운 검증 방식: 제품 방향, 밝기, 유사 이미지 기준으로 group split 구성
        - threshold tuning: 불량 누락(false negative)을 0에 가깝게 줄이는 운영 기준 탐색
        - Grad-CAM: 모델이 실제 결함 부위를 보고 판단하는지 확인
        - hard example mining: 오분류와 경계선 케이스를 재학습 데이터로 강화
        - 경량화 실험: MobileNetV3, EfficientNet-B0로 현장 배포 가능성 검토
        """
    )

    st.subheader("앙상블 Confusion Matrix")
    confusion_path = PROJECT_ROOT / "reports" / "ensemble_confusion_matrix.png"
    if confusion_path.exists():
        st.image(str(confusion_path), use_container_width=False)


def tab_input_analysis() -> None:
    st.header("탭2. 입력 변수 분석")
    st.info("이번 프로젝트는 딥러닝 이미지 분류이므로 tabular feature importance는 생략합니다. 대신 이미지에서 계산 가능한 밝기, 대비, edge 강도 같은 입력 통계를 분석합니다.")

    counts = load_counts()
    st.subheader("데이터 구성")
    st.dataframe(counts, use_container_width=True)
    st.bar_chart(counts.pivot(index="class", columns="split", values="count").fillna(0))

    stats = build_image_statistics()
    valid_stats = stats.dropna(subset=["brightness", "contrast", "edge_strength"]).copy()
    st.subheader("이미지 통계 요약")
    summary = valid_stats.groupby(["split", "class"])[["brightness", "contrast", "edge_strength"]].agg(["mean", "std", "min", "max"])
    st.dataframe(summary, use_container_width=True)

    st.subheader("클래스별 이미지 통계 분포")
    selected_metric = st.selectbox("확인할 이미지 통계", ["brightness", "contrast", "edge_strength", "red_mean", "green_mean", "blue_mean"])
    chart_df = valid_stats[valid_stats["split"] == "test"][["class", selected_metric]].copy()
    chart_df["sample"] = chart_df.groupby("class").cumcount()
    st.scatter_chart(chart_df, x="sample", y=selected_metric, color="class")

    st.subheader("상관관계")
    numeric_cols = ["brightness", "contrast", "edge_strength", "red_mean", "green_mean", "blue_mean"]
    corr = valid_stats[numeric_cols].corr()
    st.dataframe(corr, use_container_width=True)

    st.subheader("EDA에서 얻은 힌트")
    defect = valid_stats[valid_stats["class"] == "def_front"]
    ok = valid_stats[valid_stats["class"] == "ok_front"]
    hint_rows = []
    for metric in ["brightness", "contrast", "edge_strength"]:
        defect_mean = defect[metric].mean()
        ok_mean = ok[metric].mean()
        diff = defect_mean - ok_mean
        hint_rows.append(
            {
                "metric": metric,
                "defect_mean": defect_mean,
                "ok_mean": ok_mean,
                "defect_minus_ok": diff,
                "interpretation": "불량 이미지가 더 큼" if diff > 0 else "정상 이미지가 더 큼",
            }
        )
    st.dataframe(pd.DataFrame(hint_rows), use_container_width=True)
    st.markdown(
        """
        - 밝기 차이가 크면 모델이 결함 자체가 아니라 조명 조건을 학습했을 가능성을 의심해야 합니다.
        - edge 강도가 높으면 표면의 경계, 흠집, 질감 변화가 많다는 뜻일 수 있습니다.
        - contrast가 낮은 불량 이미지는 결함이 흐릿해 false negative가 될 가능성이 있습니다.
        """
    )


def attach_image_stats(predictions: pd.DataFrame) -> pd.DataFrame:
    stats = build_image_statistics()
    stat_cols = ["path", "brightness", "contrast", "edge_strength"]
    return predictions.merge(stats[stat_cols], on="path", how="left")


def tab_misclassification_analysis() -> None:
    st.header("탭3. 오분류 데이터 심화 분석")
    predictions = load_ensemble_predictions()
    if predictions is None:
        st.warning("앙상블 예측 결과가 없습니다.")
        return

    enriched = attach_image_stats(predictions)
    errors = enriched[~enriched["is_correct"]].copy()
    enriched["margin_from_threshold"] = (enriched["prob_defect"] - 0.5).abs()

    st.subheader("최고 성능 모델 기준 오분류 요약")
    error_counts = enriched["error_type"].value_counts().rename_axis("error_type").reset_index(name="count")
    st.dataframe(error_counts, use_container_width=True)
    st.bar_chart(error_counts.set_index("error_type"))

    if errors.empty:
        st.success("현재 최고 성능 모델의 오분류가 없습니다.")
        return

    st.subheader("오분류 샘플 직접 검토")
    st.write("아래 이미지는 최고 성능 앙상블 모델이 틀린 케이스입니다. 라벨과 예측, 불량 확률을 함께 확인하세요.")
    cols = st.columns(3)
    for idx, row in enumerate(errors.sort_values("margin_from_threshold").iterrows()):
        _, item = row
        with cols[idx % 3]:
            st.image(
                item["path"],
                caption=(
                    f"true={item['true_label']} / pred={item['pred_label']} / "
                    f"prob_defect={item['prob_defect']:.3f}"
                ),
                use_container_width=True,
            )

    st.subheader("아쉽게 틀린 케이스 vs 크게 틀린 케이스")
    near_miss = errors.sort_values("margin_from_threshold").head(10)
    large_margin = errors.sort_values("margin_from_threshold", ascending=False).head(10)
    left, right = st.columns(2)
    with left:
        st.write("임계치 0.5와 가까운 아쉬운 오분류")
        st.dataframe(
            near_miss[["path", "true_label", "pred_label", "prob_defect", "margin_from_threshold", "brightness", "contrast", "edge_strength"]],
            use_container_width=True,
        )
    with right:
        st.write("확신을 크게 갖고 틀린 오분류")
        st.dataframe(
            large_margin[["path", "true_label", "pred_label", "prob_defect", "margin_from_threshold", "brightness", "contrast", "edge_strength"]],
            use_container_width=True,
        )

    st.subheader("마진별 해석")
    st.markdown(
        """
        - **임계치 근처 오분류**: 모델도 헷갈린 케이스입니다. threshold 조정이나 추가 학습으로 개선될 가능성이 큽니다.
        - **큰 마진 오분류**: 모델이 강하게 확신했는데 틀린 케이스입니다. 라벨 오류, train/test 분포 차이, 조명/배경 shortcut 가능성을 우선 의심해야 합니다.
        - **False Negative**: 불량을 정상으로 보낸 케이스라 실제 공정에서는 가장 위험합니다. 이 이미지는 별도 hard example로 관리하는 것이 좋습니다.
        """
    )

    st.subheader("라벨링 오류 가능성 점검")
    suspicious = large_margin.copy()
    suspicious["label_issue_reason"] = suspicious.apply(
        lambda row: "모델이 높은 확신으로 반대 클래스를 예측함. 사람이 원본 이미지를 재검토할 후보"
        if row["margin_from_threshold"] > 0.4
        else "모델도 애매하게 본 케이스. 라벨 오류보다는 경계 사례 가능성",
        axis=1,
    )
    st.dataframe(
        suspicious[["path", "true_label", "pred_label", "prob_defect", "margin_from_threshold", "label_issue_reason"]],
        use_container_width=True,
    )

    st.subheader("모델 고도화 재계획")
    st.markdown(
        """
        1. 오분류 3장을 사람이 직접 검수해 라벨 오류 여부를 먼저 확인합니다.
        2. false negative 이미지를 별도 목록으로 저장하고, 다음 학습에서 가중치를 높이거나 oversampling합니다.
        3. 임계치를 0.5 고정이 아니라 false negative 최소화 기준으로 재탐색합니다.
        4. Grad-CAM을 추가해 모델이 제품 결함 부위를 보는지, 배경/조명 shortcut을 보는지 검증합니다.
        5. 현재 성능이 매우 높으므로, 유사 이미지 누수를 피하는 더 엄격한 validation split을 설계합니다.
        """
    )


def main() -> None:
    st.title("Casting Product Defect Inspection")
    st.caption("주조 제품 이미지 기반 정상/불량 분류 모델 실험, 입력 분석, 오분류 심화 분석 대시보드")

    tab1, tab2, tab3 = st.tabs(["탭1: 실험 결과", "탭2: 입력 변수 분석", "탭3: 오분류 데이터 심화 분석"])
    with tab1:
        tab_experiment_results()
    with tab2:
        tab_input_analysis()
    with tab3:
        tab_misclassification_analysis()


if __name__ == "__main__":
    main()
