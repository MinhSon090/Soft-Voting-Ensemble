from decision_tree_model import HeartDiseaseDecisionTree
import os


def main():
    """Hàm chính để huấn luyện và đánh giá model Decision Tree"""
    
    # Tạo thư mục output
    output_dir = 'decision_tree_results'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("="*60)
    print("HUẤN LUYỆN MODEL DECISION TREE CHO DỰ ĐOÁN BỆNH TIM (IMPROVED)")
    print("="*60)
    
    # Khởi tạo model với các cải tiến
    dt = HeartDiseaseDecisionTree(
        max_depth=None, 
        criterion='gini', 
        random_state=42,
        class_weight='balanced',  # Xử lý class imbalance
        ccp_alpha=0.0,  # Cost complexity pruning
        use_feature_engineering=True,  # Feature engineering
        handle_imbalance=True,  # SMOTE
        remove_outliers=True,  # Loại outliers
        use_calibration=True  # Calibrate probabilities
    )
    
    # Tải dữ liệu
    data_file = '../uci_heart_disease_full.csv'
    dt.load_data(data_file)
    
    # Tiền xử lý (70% train, 15% val, 15% test)
    dt.preprocess_data(test_size=0.15, val_size=0.15, random_state=42)
    
    # Tìm max_depth tốt nhất
    best_depth = dt.tune_max_depth(depth_range=range(1, 21), 
                                    save_path=os.path.join(output_dir, 'dt_depth_tuning.png'))
    
    # Cập nhật model với depth tốt nhất
    print(f"\nCập nhật model với max_depth = {best_depth}")
    dt.max_depth = best_depth
    dt.model = dt.model.__class__(
        max_depth=best_depth,
        criterion=dt.criterion,
        random_state=dt.random_state
    )
    
    # Huấn luyện model
    dt.train()
    
    # Đánh giá model
    results = dt.evaluate()
    
    # Vẽ các biểu đồ
    dt.plot_confusion_matrix(save_path=os.path.join(output_dir, 'dt_confusion_matrix.png'))
    dt.plot_roc_curve(save_path=os.path.join(output_dir, 'dt_roc_curve.png'))
    dt.plot_feature_importance(save_path=os.path.join(output_dir, 'dt_feature_importance.png'))
    dt.plot_tree_visualization(save_path=os.path.join(output_dir, 'dt_tree_visualization.png'))
    
    # Tùy chọn: Thực hiện RandomizedSearch để tìm tham số tốt nhất (nhanh hơn)
    use_gridsearch = True
    if use_gridsearch:
        print("\n" + "="*60)
        print("RANDOMIZED SEARCH ĐỂ TÌM THAM SỐ TỐI ƯU")
        print("="*60)
        
        best_params = dt.grid_search(use_randomized=True)
        
        # Đánh giá lại với tham số tốt nhất
        print("\nĐánh giá lại model với tham số tốt nhất...")
        results = dt.evaluate()
        dt.plot_confusion_matrix(save_path=os.path.join(output_dir, 'dt_confusion_matrix_optimized.png'))
        dt.plot_roc_curve(save_path=os.path.join(output_dir, 'dt_roc_curve_optimized.png'))
        dt.plot_feature_importance(save_path=os.path.join(output_dir, 'dt_feature_importance_optimized.png'))
        dt.plot_tree_visualization(save_path=os.path.join(output_dir, 'dt_tree_visualization_optimized.png'))
    
    # Lưu model sau khi train
    dt.save_model(
        model_path=os.path.join(output_dir, 'dt_heart_disease_model.pkl'),
        scaler_path=os.path.join(output_dir, 'dt_scaler.pkl')
    )
    
    # Xuất metrics ra Excel
    dt.export_metrics_to_excel(results, filename=os.path.join(output_dir, 'dt_metrics.xlsx'))
    
    print("\n" + "="*60)
    print("HOÀN THÀNH!")
    print("="*60)
    print("\nKết quả:")
    if results['val_accuracy']:
        print(f"- Độ chính xác trên validation set: {results['val_accuracy']*100:.2f}%")
    print(f"- Độ chính xác trên test set: {results['test_accuracy']*100:.2f}%")
    print(f"- Precision: {results['precision']:.4f}")
    print(f"- Recall: {results['recall']:.4f}")
    print(f"- F1-Score: {results['f1_score']:.4f}")
    print(f"- ROC AUC Score: {results['roc_auc']:.4f}")
    print(f"- 10-Fold Cross-Validation Mean: {results['cv_scores'].mean():.4f}")
    
    # Demo dự đoán
    print("\n" + "="*60)
    print("DEMO DỰ ĐOÁN")
    print("="*60)
    
    # Lấy một mẫu từ raw test data (đã được lưu trước khi transform)
    import pandas as pd
    if dt.X_test_raw is not None:
        sample_raw = pd.DataFrame([dt.X_test_raw.iloc[0]])
        actual_label = dt.y_test.iloc[0] if hasattr(dt.y_test, 'iloc') else dt.y_test[0]
        
        prediction, probability = dt.predict(sample_raw)
        
        print(f"\nMẫu dự đoán (raw features):")
        for col in sample_raw.columns:
            print(f"  {col}: {sample_raw[col].values[0]}")
        
        print(f"\nNhãn thực tế: {'Có bệnh tim' if actual_label == 1 else 'Không có bệnh tim'}")
        print(f"Kết quả dự đoán: {'Có bệnh tim' if prediction[0] == 1 else 'Không có bệnh tim'}")
        print(f"Xác suất không bệnh: {probability[0][0]:.4f}")
        print(f"Xác suất có bệnh: {probability[0][1]:.4f}")
        print(f"Độ tin cậy: {max(probability[0]):.2%}")
    else:
        print("Không có raw test data để demo")
    
    print(f"\n✓ Tất cả kết quả đã được lưu trong thư mục: {output_dir}")


if __name__ == "__main__":
    main()
