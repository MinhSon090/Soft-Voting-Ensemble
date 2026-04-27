import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_score, recall_score, f1_score
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from scipy import stats
import matplotlib
matplotlib.use('Agg')  # <--- THÊM DÒNG NÀY ĐỂ FIX LỖI (Bắt buộc trước khi import pyplot)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
import warnings
warnings.filterwarnings('ignore')


class HeartDiseaseDecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, criterion='gini', 
                 random_state=42, class_weight='balanced', ccp_alpha=0.0, use_feature_engineering=True,
                 handle_imbalance=True, remove_outliers=True, use_calibration=True):
        """
        Khởi tạo model Decision Tree cho dự đoán bệnh tim (IMPROVED VERSION)
        
        Parameters:
        -----------
        max_depth : int, default=None
            Độ sâu tối đa của cây
        min_samples_split : int, default=2
            Số mẫu tối thiểu để chia node
        min_samples_leaf : int, default=1
            Số mẫu tối thiểu ở mỗi lá
        criterion : {'gini', 'entropy'}, default='gini'
            Hàm đo độ tinh khiết
        random_state : int, default=42
            Random seed
        class_weight : str or dict, default='balanced'
            Xử lý class imbalance
        ccp_alpha : float, default=0.0
            Cost complexity pruning parameter
        use_feature_engineering : bool, default=True
            Sử dụng feature engineering
        handle_imbalance : bool, default=True
            Sử dụng SMOTE để xử lý imbalance
        remove_outliers : bool, default=True
            Loại bỏ outliers
        use_calibration : bool, default=True
            Calibrate probability predictions
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.random_state = random_state
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.use_feature_engineering = use_feature_engineering
        self.handle_imbalance = handle_imbalance
        self.remove_outliers = remove_outliers
        self.use_calibration = use_calibration
        
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            random_state=random_state,
            class_weight=class_weight,
            ccp_alpha=ccp_alpha
        )
        self.scaler = StandardScaler()
        self.poly_features = None
        self.feature_selector = None
        self.calibrated_model = None
        self.X_train = None
        self.X_test = None
        self.X_val = None
        self.y_train = None
        self.y_test = None
        self.y_val = None
        self.X_test_raw = None  # Lưu raw test data cho demo
        self.feature_names = None
        self.original_feature_names = None
        self.outlier_detector = None
        
    def load_data(self, file_path):
        """Tải dữ liệu từ file CSV"""
        print(f"Đang tải dữ liệu từ {file_path}...")
        self.data = pd.read_csv(file_path)
        print(f"Dữ liệu đã tải: {self.data.shape[0]} hàng, {self.data.shape[1]} cột")
        return self.data
    
    def preprocess_data(self, test_size=0.15, val_size=0.15, random_state=42):
        """Tiền xử lý dữ liệu với các cải tiến (IMPROVED)"""
        print("\nĐang tiền xử lý dữ liệu với các cải tiến...")
        
        # Tách features và target
        X = self.data.drop('target', axis=1)
        y = self.data['target']
        self.original_feature_names = X.columns.tolist()
        
        # Kiểm tra class distribution
        print(f"\nClass distribution ban đầu:")
        print(y.value_counts())
        print(f"Class 0: {(y==0).sum()} ({(y==0).sum()/len(y)*100:.2f}%)")
        print(f"Class 1: {(y==1).sum()} ({(y==1).sum()/len(y)*100:.2f}%)")
        
        # Chia dữ liệu train/temp (temp sẽ chia thành val/test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(test_size + val_size), random_state=random_state, stratify=y
        )
        
        # Chia temp thành validation và test
        val_ratio = val_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1-val_ratio), random_state=random_state, stratify=y_temp
        )
        
        # Lưu raw test data (trước khi transform) để dùng cho demo
        self.X_test_raw = X_test.copy()
        
        # 1. XỬ LÝ OUTLIERS (trên train set)
        if self.remove_outliers:
            print("\n[1/5] Đang xử lý outliers...")
            X_train, y_train = self._remove_outliers(X_train, y_train)
            print(f"Sau khi loại outliers: {X_train.shape[0]} samples")
        
        # 2. CHUẨN HÓA DỮ LIỆU
        print("\n[2/5] Đang chuẩn hóa dữ liệu...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 3. FEATURE ENGINEERING
        if self.use_feature_engineering:
            print("\n[3/5] Đang thực hiện Feature Engineering...")
            X_train_scaled, X_val_scaled, X_test_scaled = self._feature_engineering(
                X_train_scaled, X_val_scaled, X_test_scaled
            )
        
        # 4. XỬ LÝ CLASS IMBALANCE với SMOTE
        if self.handle_imbalance:
            print("\n[4/5] Đang xử lý class imbalance với SMOTE...")
            X_train_scaled, y_train = self._handle_imbalance(X_train_scaled, y_train)
            print(f"Sau SMOTE:")
            print(f"Class 0: {(y_train==0).sum()} samples")
            print(f"Class 1: {(y_train==1).sum()} samples")
        
        # 5. FEATURE SELECTION
        print("\n[5/5] Đang thực hiện Feature Selection...")
        X_train_scaled, X_val_scaled, X_test_scaled = self._select_features(
            X_train_scaled, X_val_scaled, X_test_scaled, y_train
        )
        
        self.X_train = X_train_scaled
        self.X_val = X_val_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        print(f"\n✓ Hoàn thành tiền xử lý!")
        print(f"Train set: {self.X_train.shape}")
        print(f"Validation set: {self.X_val.shape}")
        print(f"Test set: {self.X_test.shape}")
    
    def _remove_outliers(self, X, y):
        """Loại bỏ outliers sử dụng Isolation Forest"""
        self.outlier_detector = IsolationForest(
            contamination=0.1,
            random_state=self.random_state
        )
        outlier_pred = self.outlier_detector.fit_predict(X)
        mask = outlier_pred == 1
        return X[mask], y[mask]
    
    def _feature_engineering(self, X_train, X_val, X_test):
        """
        Tạo các features mới (Feature Engineering) - Phiên bản An toàn
        Tự động kiểm tra cột có tồn tại không trước khi tính toán.
        """
        # Gộp lại để xử lý một lần
        X_train_df = pd.DataFrame(X_train, columns=self.feature_names)
        X_val_df = pd.DataFrame(X_val, columns=self.feature_names)
        X_test_df = pd.DataFrame(X_test, columns=self.feature_names)
        
        # Thêm cột cờ để đánh dấu tập dữ liệu
        X_train_df['dataset_type'] = 'train'
        X_val_df['dataset_type'] = 'val'
        X_test_df['dataset_type'] = 'test'
        
        df = pd.concat([X_train_df, X_val_df, X_test_df], axis=0)
        
        # --- BẮT ĐẦU FEATURE ENGINEERING (AN TOÀN) ---
        
        # 1. Interaction: Age * Cholesterol
        if 'age' in df.columns and 'chol' in df.columns:
            df['age_chol_interaction'] = df['age'] * df['chol']
            
        # 2. Heart Rate Reserve (Max Heart Rate - Resting Heart Rate)
        # Giả định Resting Heart Rate thấp hơn Max (dùng 70 nếu không có dữ liệu)
        if 'thalach' in df.columns:
            df['heart_rate_reserve'] = df['thalach'] - 70 
            
        # 3. Blood Pressure / Heart Rate
        if 'trestbps' in df.columns and 'thalach' in df.columns:
            # Cộng 1 để tránh chia cho 0
            df['bp_hr_ratio'] = df['trestbps'] / (df['thalach'] + 1)
            
        # 4. Log transform cho Oldpeak (nếu có)
        if 'oldpeak' in df.columns:
            # Cộng 1 vì oldpeak có thể bằng 0, và log(0) là vô cực
            df['log_oldpeak'] = np.log1p(df['oldpeak'].clip(lower=0))

        # 5. Interaction: Sex * CP (Giới tính và loại đau ngực)
        if 'sex' in df.columns and 'cp' in df.columns:
             df['sex_cp_interaction'] = df['sex'] * df['cp']

        # --- KẾT THÚC FEATURE ENGINEERING ---

        # Tách lại ra các tập
        X_train_new = df[df['dataset_type'] == 'train'].drop('dataset_type', axis=1)
        X_val_new = df[df['dataset_type'] == 'val'].drop('dataset_type', axis=1)
        X_test_new = df[df['dataset_type'] == 'test'].drop('dataset_type', axis=1)
        
        # Cập nhật feature names mới
        self.feature_names = X_train_new.columns.tolist()
        
        # Chuẩn hóa dữ liệu (Scaling)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_new)
        X_val_scaled = scaler.transform(X_val_new)
        X_test_scaled = scaler.transform(X_test_new)
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def _handle_imbalance(self, X, y):
        """Xử lý class imbalance bằng SMOTE"""
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        return X_resampled, y_resampled
    
    def _select_features(self, X_train, X_val, X_test, y_train, k=15):
        """Feature selection sử dụng SelectKBest"""
        # Chỉ select nếu có nhiều hơn k features
        if X_train.shape[1] <= k:
            print(f"  - Giữ tất cả {X_train.shape[1]} features")
            return X_train, X_val, X_test
        
        self.feature_selector = SelectKBest(score_func=f_classif, k=k)
        X_train_selected = self.feature_selector.fit_transform(X_train, y_train)
        X_val_selected = self.feature_selector.transform(X_val)
        X_test_selected = self.feature_selector.transform(X_test)
        
        # Cập nhật feature names
        if self.feature_names:
            selected_mask = self.feature_selector.get_support()
            self.feature_names = [name for name, selected in zip(self.feature_names, selected_mask) if selected]
        
        print(f"  - Đã chọn {k} features tốt nhất từ {X_train.shape[1]} features")
        return X_train_selected, X_val_selected, X_test_selected
        
    def train(self):
        """Huấn luyện model Decision Tree với calibration (IMPROVED)"""
        print("\nĐang huấn luyện model Decision Tree...")
        self.model.fit(self.X_train, self.y_train)
        
        # Đánh giá trên validation set
        if self.X_val is not None:
            val_score = self.model.score(self.X_val, self.y_val)
            print(f"Validation Accuracy: {val_score:.4f}")
        
        # Calibrate probability predictions
        if self.use_calibration:
            print("Đang calibrate probability predictions...")
            self.calibrated_model = CalibratedClassifierCV(
                self.model, 
                method='sigmoid', 
                cv='prefit'
            )
            self.calibrated_model.fit(self.X_val, self.y_val)
            print("✓ Calibration hoàn tất!")
        
        print("✓ Huấn luyện hoàn tất!")
        
    def evaluate(self):
        """Đánh giá model (IMPROVED VERSION)"""
        print("\n" + "="*60)
        print("KẾT QUẢ ĐÁNH GIÁ MODEL DECISION TREE (IMPROVED)")
        print("="*60)
        
        # Sử dụng calibrated model nếu có
        eval_model = self.calibrated_model if self.use_calibration and self.calibrated_model else self.model
        
        # Dự đoán
        y_train_pred = eval_model.predict(self.X_train)
        y_val_pred = eval_model.predict(self.X_val) if self.X_val is not None else None
        y_test_pred = eval_model.predict(self.X_test)
        
        # Tính toán các metrics
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        val_accuracy = accuracy_score(self.y_val, y_val_pred) if y_val_pred is not None else None
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        # Precision, Recall, F1-Score cho test set
        precision = precision_score(self.y_test, y_test_pred, average='weighted')
        recall = recall_score(self.y_test, y_test_pred, average='weighted')
        f1 = f1_score(self.y_test, y_test_pred, average='weighted')
        
        # Precision, Recall, F1 cho từng class
        precision_per_class = precision_score(self.y_test, y_test_pred, average=None)
        recall_per_class = recall_score(self.y_test, y_test_pred, average=None)
        f1_per_class = f1_score(self.y_test, y_test_pred, average=None)
        
        print(f"\nĐộ chính xác trên tập train: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        if val_accuracy:
            print(f"Độ chính xác trên tập validation: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
        print(f"Độ chính xác trên tập test: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"Precision (weighted): {precision:.4f}")
        print(f"Recall (weighted): {recall:.4f}")
        print(f"F1-Score (weighted): {f1:.4f}")
        
        # Cross-validation với StratifiedKFold
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=self.random_state)
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=skf, scoring='accuracy')
        print(f"\nStratified 10-Fold Cross-Validation Scores: {cv_scores}")
        print(f"CV Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Classification report
        print("\n" + "-"*60)
        print("CLASSIFICATION REPORT (Test Set):")
        print("-"*60)
        print(classification_report(self.y_test, y_test_pred, 
                                   target_names=['Không bệnh (0)', 'Có bệnh (1)']))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        # ROC AUC Score (sử dụng calibrated probabilities)
        y_test_proba = eval_model.predict_proba(self.X_test)[:, 1]
        roc_auc = roc_auc_score(self.y_test, y_test_proba)
        print(f"\nROC AUC Score: {roc_auc:.4f}")
        
        # Feature Importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n" + "-"*60)
        print("FEATURE IMPORTANCE (Top 10):")
        print("-"*60)
        print(feature_importance.head(10).to_string(index=False))
        
        return {
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'cv_scores': cv_scores,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'feature_importance': feature_importance
        }
    
    def plot_confusion_matrix(self, save_path='dt_confusion_matrix.png'):
        """Vẽ confusion matrix"""
        eval_model = self.calibrated_model if self.use_calibration and self.calibrated_model else self.model
        y_pred = eval_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                   xticklabels=['Không bệnh', 'Có bệnh'],
                   yticklabels=['Không bệnh', 'Có bệnh'])
        plt.title('Confusion Matrix - Decision Tree Model')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nĐã lưu confusion matrix tại: {save_path}")
        plt.close()
        
    def plot_roc_curve(self, save_path='dt_roc_curve.png'):
        """Vẽ ROC curve"""
        eval_model = self.calibrated_model if self.use_calibration and self.calibrated_model else self.model
        y_proba = eval_model.predict_proba(self.X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(self.y_test, y_proba)
        roc_auc = roc_auc_score(self.y_test, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='green', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Decision Tree Model')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu ROC curve tại: {save_path}")
        plt.close()
    
    def plot_feature_importance(self, save_path='dt_feature_importance.png', top_n=10):
        """Vẽ biểu đồ feature importance"""
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(feature_importance)), feature_importance['importance'], color='green')
        plt.yticks(range(len(feature_importance)), feature_importance['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance - Decision Tree')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu feature importance tại: {save_path}")
        plt.close()
    
    def plot_tree_visualization(self, save_path='dt_tree_visualization.png', max_depth_display=3):
        """Vẽ cây quyết định"""
        plt.figure(figsize=(20, 10))
        plot_tree(self.model, 
                 feature_names=self.feature_names,
                 class_names=['Không bệnh', 'Có bệnh'],
                 filled=True,
                 rounded=True,
                 max_depth=max_depth_display,
                 fontsize=10)
        plt.title('Decision Tree Visualization')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu tree visualization tại: {save_path}")
        plt.close()
        
    def tune_max_depth(self, depth_range=range(1, 21), save_path='dt_depth_tuning.png'):
        """Tìm max_depth tốt nhất với validation set (IMPROVED)"""
        print("\nĐang tìm max_depth tốt nhất...")
        
        train_scores = []
        val_scores = []
        test_scores = []
        
        for depth in depth_range:
            dt = DecisionTreeClassifier(
                max_depth=depth, 
                random_state=self.random_state,
                class_weight=self.class_weight
            )
            dt.fit(self.X_train, self.y_train)
            
            train_scores.append(dt.score(self.X_train, self.y_train))
            if self.X_val is not None:
                val_scores.append(dt.score(self.X_val, self.y_val))
            test_scores.append(dt.score(self.X_test, self.y_test))
        
        # Vẽ biểu đồ
        plt.figure(figsize=(12, 6))
        plt.plot(depth_range, train_scores, marker='o', label='Train Score', linewidth=2)
        if val_scores:
            plt.plot(depth_range, val_scores, marker='^', label='Validation Score', linewidth=2)
        plt.plot(depth_range, test_scores, marker='s', label='Test Score', linewidth=2)
        plt.xlabel('Max Depth', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Decision Tree: Accuracy vs Max Depth (with Validation)', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu biểu đồ depth tuning tại: {save_path}")
        plt.close()
        
        # Tìm depth tốt nhất dựa trên validation (nếu có) hoặc test
        if val_scores:
            best_depth = depth_range[val_scores.index(max(val_scores))]
            print(f"\nMax depth tốt nhất (dựa trên validation): {best_depth}")
            print(f"Validation accuracy tốt nhất: {max(val_scores):.4f}")
            print(f"Test accuracy tương ứng: {test_scores[val_scores.index(max(val_scores))]:.4f}")
        else:
            best_depth = depth_range[test_scores.index(max(test_scores))]
            print(f"\nMax depth tốt nhất: {best_depth}")
            print(f"Độ chính xác tốt nhất: {max(test_scores):.4f}")
        
        return best_depth
    
    def grid_search(self, use_randomized=True):
        """Tìm kiếm tham số tốt nhất bằng RandomizedSearch hoặc GridSearch (IMPROVED)"""
        
        if use_randomized:
            print("\nĐang thực hiện RandomizedSearchCV (nhanh hơn)...")
            param_distributions = {
                'max_depth': [3, 5, 7, 9, 11, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10, 15, 20, 30],
                'min_samples_leaf': [1, 2, 4, 6, 8, 10],
                'criterion': ['gini', 'entropy'],
                'splitter': ['best', 'random'],
                'max_features': ['sqrt', 'log2', None],
                'ccp_alpha': [0.0, 0.001, 0.01, 0.02, 0.05],
                'class_weight': ['balanced', None]
            }
            
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            
            search = RandomizedSearchCV(
                DecisionTreeClassifier(random_state=self.random_state),
                param_distributions,
                n_iter=100,
                cv=skf,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1,
                random_state=self.random_state
            )
        else:
            print("\nĐang thực hiện GridSearchCV...")
            param_grid = {
                'max_depth': [3, 5, 7, 9, 11, 15, 20, None],
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 4, 8],
                'criterion': ['gini', 'entropy'],
                'ccp_alpha': [0.0, 0.01, 0.02],
                'class_weight': ['balanced', None]
            }
            
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            
            search = GridSearchCV(
                DecisionTreeClassifier(random_state=self.random_state),
                param_grid,
                cv=skf,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
        
        search.fit(self.X_train, self.y_train)
        
        print("\nTham số tốt nhất:", search.best_params_)
        print(f"ROC AUC tốt nhất (CV): {search.best_score_:.4f}")
        
        # Cập nhật model với tham số tốt nhất
        self.model = search.best_estimator_
        
        # Re-calibrate nếu cần
        if self.use_calibration and self.X_val is not None:
            print("Đang re-calibrate model với tham số tốt nhất...")
            self.calibrated_model = CalibratedClassifierCV(
                self.model, 
                method='sigmoid', 
                cv='prefit'
            )
            self.calibrated_model.fit(self.X_val, self.y_val)
        
        return search.best_params_
    
    def predict(self, X):
        """
        Dự đoán nhãn cho dữ liệu mới (Phiên bản tự động khớp features)
        """
        # --- BƯỚC 1: CHUẨN BỊ DỮ LIỆU ĐẦU VÀO ---
        # Đảm bảo X là DataFrame
        if isinstance(X, pd.Series):
            X = pd.DataFrame([X])
        elif isinstance(X, np.ndarray) and X.ndim == 1:
            # Cố gắng lấy tên cột nếu có, nếu không thì dùng index
            cols = self.feature_names[:len(X)] if hasattr(self, 'feature_names') else None
            X = pd.DataFrame([X], columns=cols)
        
        # Copy để không ảnh hưởng dữ liệu gốc
        X_df = X.copy()
        
        # --- BƯỚC 2: FEATURE ENGINEERING (Tạo features tiềm năng) ---
        if self.use_feature_engineering:
            # Chỉ tạo nếu có đủ cột nguyên liệu
            if 'age' in X_df.columns and 'chol' in X_df.columns:
                X_df['age_chol_interaction'] = X_df['age'] * X_df['chol']
            if 'thalach' in X_df.columns:
                X_df['heart_rate_reserve'] = X_df['thalach'] - 70
            if 'trestbps' in X_df.columns and 'thalach' in X_df.columns:
                X_df['bp_hr_ratio'] = X_df['trestbps'] / (X_df['thalach'] + 1)
            if 'oldpeak' in X_df.columns:
                X_df['log_oldpeak'] = np.log1p(X_df['oldpeak'].clip(lower=0))
            if 'sex' in X_df.columns and 'cp' in X_df.columns:
                X_df['sex_cp_interaction'] = X_df['sex'] * X_df['cp']

        # --- BƯỚC 3: ĐỒNG BỘ CỘT VỚI SCALER (FIX LỖI QUAN TRỌNG) ---
        # Kiểm tra xem Scaler lúc train đã dùng những cột nào
        if hasattr(self.scaler, 'feature_names_in_'):
            expected_cols = self.scaler.feature_names_in_
            
            # 1. Bổ sung các cột thiếu (nếu có) bằng 0
            for col in expected_cols:
                if col not in X_df.columns:
                    X_df[col] = 0 
            
            # 2. Chỉ giữ lại đúng các cột mà Scaler yêu cầu (vứt bỏ các cột thừa)
            X_df = X_df[expected_cols]
        
        # --- BƯỚC 4: SCALING ---
        if self.scaler:
            try:
                X_scaled = self.scaler.transform(X_df)
            except Exception as e:
                # Fallback: Nếu lỗi tên cột, thử convert sang numpy array
                X_scaled = self.scaler.transform(X_df.values)
        else:
            X_scaled = X_df

        # --- BƯỚC 5: FEATURE SELECTION (Nếu có) ---
        # Nếu model dùng SelectKBest hoặc RFE, áp dụng nó
        if hasattr(self, 'selector') and self.selector is not None:
            try:
                X_scaled = self.selector.transform(X_scaled)
            except: pass
        elif hasattr(self, 'rfe') and self.rfe is not None:
             try:
                X_scaled = self.rfe.transform(X_scaled)
             except: pass

        # --- BƯỚC 6: PREDICT ---
        # Chọn model (Calibrated hoặc Gốc)
        eval_model = self.calibrated_model if self.use_calibration and self.calibrated_model else self.model
        
        try:
            predictions = eval_model.predict(X_scaled)
            
            try:
                probabilities = eval_model.predict_proba(X_scaled)
            except:
                probabilities = None
                
            return predictions, probabilities
            
        except ValueError as e:
            print(f"Lỗi kích thước khi predict: {e}")
            print(f"Shape hiện tại: {X_scaled.shape}")
            # Trường hợp xấu nhất: Trả về lỗi
            raise e
    
    def save_model(self, model_path='dt_heart_disease_model.pkl', 
                   scaler_path='dt_scaler.pkl'):
        """Lưu model và các components (IMPROVED)"""
        # Lưu model chính
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        # Lưu calibrated model nếu có
        if self.calibrated_model:
            calibrated_path = model_path.replace('.pkl', '_calibrated.pkl')
            joblib.dump(self.calibrated_model, calibrated_path)
            print(f"Đã lưu calibrated model tại: {calibrated_path}")
        
        # Lưu feature selector nếu có
        if self.feature_selector:
            selector_path = model_path.replace('.pkl', '_feature_selector.pkl')
            joblib.dump(self.feature_selector, selector_path)
            print(f"Đã lưu feature selector tại: {selector_path}")
        
        # Lưu config
        config = {
            'use_feature_engineering': self.use_feature_engineering,
            'handle_imbalance': self.handle_imbalance,
            'remove_outliers': self.remove_outliers,
            'use_calibration': self.use_calibration,
            'original_feature_names': self.original_feature_names,
            'feature_names': self.feature_names
        }
        config_path = model_path.replace('.pkl', '_config.pkl')
        joblib.dump(config, config_path)
        
        print(f"\n✓ Đã lưu model tại: {model_path}")
        print(f"✓ Đã lưu scaler tại: {scaler_path}")
        print(f"✓ Đã lưu config tại: {config_path}")
        
    def load_model(self, model_path='dt_heart_disease_model.pkl', 
                   scaler_path='dt_scaler.pkl'):
        """Tải model và các components (IMPROVED)"""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        
        # Load calibrated model nếu có
        calibrated_path = model_path.replace('.pkl', '_calibrated.pkl')
        try:
            self.calibrated_model = joblib.load(calibrated_path)
            print(f"Đã tải calibrated model từ: {calibrated_path}")
        except:
            print("Không tìm thấy calibrated model")
        
        # Load feature selector nếu có
        selector_path = model_path.replace('.pkl', '_feature_selector.pkl')
        try:
            self.feature_selector = joblib.load(selector_path)
            print(f"Đã tải feature selector từ: {selector_path}")
        except:
            print("Không tìm thấy feature selector")
        
        # Load config
        config_path = model_path.replace('.pkl', '_config.pkl')
        try:
            config = joblib.load(config_path)
            self.use_feature_engineering = config.get('use_feature_engineering', True)
            self.handle_imbalance = config.get('handle_imbalance', True)
            self.remove_outliers = config.get('remove_outliers', True)
            self.use_calibration = config.get('use_calibration', True)
            self.original_feature_names = config.get('original_feature_names', None)
            self.feature_names = config.get('feature_names', None)
            print(f"Đã tải config từ: {config_path}")
        except:
            print("Không tìm thấy config file")
        
        print(f"\n✓ Đã tải model từ: {model_path}")
        print(f"✓ Đã tải scaler từ: {scaler_path}")
    
    def export_metrics_to_excel(self, results, filename='dt_metrics.xlsx'):
        """Xuất các metrics ra file Excel"""
        print(f"\nĐang xuất kết quả ra file Excel...")
        
        wb = Workbook()
        ws = wb.active
        ws.title = "Decision Tree Metrics"
        
        # Định dạng style
        header_fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)
        cell_alignment = Alignment(horizontal="center", vertical="center")
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        # Tiêu đề chính
        ws.merge_cells('A1:B1')
        ws['A1'] = 'DECISION TREE MODEL - EVALUATION METRICS'
        ws['A1'].font = Font(bold=True, size=14)
        ws['A1'].alignment = cell_alignment
        ws['A1'].fill = PatternFill(start_color="385723", end_color="385723", fill_type="solid")
        ws['A1'].font = Font(bold=True, color="FFFFFF", size=14)
        
        # Header cho metrics tổng quan
        ws['A3'] = 'Metric'
        ws['B3'] = 'Value'
        ws['A3'].fill = header_fill
        ws['B3'].fill = header_fill
        ws['A3'].font = header_font
        ws['B3'].font = header_font
        ws['A3'].alignment = cell_alignment
        ws['B3'].alignment = cell_alignment
        
        # Dữ liệu metrics
        metrics_data = [
            ['Accuracy', f"{results['test_accuracy']:.4f}"],
            ['Precision', f"{results['precision']:.4f}"],
            ['Recall', f"{results['recall']:.4f}"],
            ['F1-Score', f"{results['f1_score']:.4f}"],
            ['AUC', f"{results['roc_auc']:.4f}"]
        ]
        
        row = 4
        for metric_name, metric_value in metrics_data:
            ws[f'A{row}'] = metric_name
            ws[f'B{row}'] = metric_value
            ws[f'A{row}'].alignment = cell_alignment
            ws[f'B{row}'].alignment = cell_alignment
            ws[f'A{row}'].border = border
            ws[f'B{row}'].border = border
            row += 1
        
        # Metrics per class
        row += 2
        ws.merge_cells(f'A{row}:D{row}')
        ws[f'A{row}'] = 'METRICS PER CLASS'
        ws[f'A{row}'].font = Font(bold=True, size=12)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'A{row}'].fill = PatternFill(start_color="385723", end_color="385723", fill_type="solid")
        ws[f'A{row}'].font = Font(bold=True, color="FFFFFF", size=12)
        
        row += 1
        headers = ['Class', 'Precision', 'Recall', 'F1-Score']
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=row, column=col)
            cell.value = header
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = cell_alignment
            cell.border = border
        
        row += 1
        class_names = ['Class 0 (Không bệnh)', 'Class 1 (Có bệnh)']
        for i, class_name in enumerate(class_names):
            ws.cell(row=row, column=1, value=class_name)
            ws.cell(row=row, column=2, value=f"{results['precision_per_class'][i]:.4f}")
            ws.cell(row=row, column=3, value=f"{results['recall_per_class'][i]:.4f}")
            ws.cell(row=row, column=4, value=f"{results['f1_per_class'][i]:.4f}")
            
            for col in range(1, 5):
                ws.cell(row=row, column=col).alignment = cell_alignment
                ws.cell(row=row, column=col).border = border
            row += 1
        
        # Cross-Validation Scores
        row += 2
        ws.merge_cells(f'A{row}:B{row}')
        ws[f'A{row}'] = 'CROSS-VALIDATION SCORES'
        ws[f'A{row}'].font = Font(bold=True, size=12)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'A{row}'].fill = PatternFill(start_color="385723", end_color="385723", fill_type="solid")
        ws[f'A{row}'].font = Font(bold=True, color="FFFFFF", size=12)
        
        row += 1
        ws[f'A{row}'] = 'Fold'
        ws[f'B{row}'] = 'Score'
        ws[f'A{row}'].fill = header_fill
        ws[f'B{row}'].fill = header_fill
        ws[f'A{row}'].font = header_font
        ws[f'B{row}'].font = header_font
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'B{row}'].alignment = cell_alignment
        
        row += 1
        for i, score in enumerate(results['cv_scores'], 1):
            ws[f'A{row}'] = f'Fold {i}'
            ws[f'B{row}'] = f'{score:.4f}'
            ws[f'A{row}'].alignment = cell_alignment
            ws[f'B{row}'].alignment = cell_alignment
            ws[f'A{row}'].border = border
            ws[f'B{row}'].border = border
            row += 1
        
        ws[f'A{row}'] = 'Mean'
        ws[f'B{row}'] = f'{results["cv_scores"].mean():.4f}'
        ws[f'A{row}'].font = Font(bold=True)
        ws[f'B{row}'].font = Font(bold=True)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'B{row}'].alignment = cell_alignment
        ws[f'A{row}'].border = border
        ws[f'B{row}'].border = border
        
        row += 1
        ws[f'A{row}'] = 'Std Dev'
        ws[f'B{row}'] = f'{results["cv_scores"].std():.4f}'
        ws[f'A{row}'].font = Font(bold=True)
        ws[f'B{row}'].font = Font(bold=True)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'B{row}'].alignment = cell_alignment
        ws[f'A{row}'].border = border
        ws[f'B{row}'].border = border
        
        # Confusion Matrix
        row += 3
        ws.merge_cells(f'A{row}:C{row}')
        ws[f'A{row}'] = 'CONFUSION MATRIX'
        ws[f'A{row}'].font = Font(bold=True, size=12)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'A{row}'].fill = PatternFill(start_color="385723", end_color="385723", fill_type="solid")
        ws[f'A{row}'].font = Font(bold=True, color="FFFFFF", size=12)
        
        row += 1
        ws[f'A{row}'] = ''
        ws[f'B{row}'] = 'Predicted 0'
        ws[f'C{row}'] = 'Predicted 1'
        for col in ['A', 'B', 'C']:
            ws[f'{col}{row}'].fill = header_fill
            ws[f'{col}{row}'].font = header_font
            ws[f'{col}{row}'].alignment = cell_alignment
            ws[f'{col}{row}'].border = border
        
        cm = results['confusion_matrix']
        row += 1
        ws[f'A{row}'] = 'Actual 0'
        ws[f'B{row}'] = cm[0][0]
        ws[f'C{row}'] = cm[0][1]
        for col in ['A', 'B', 'C']:
            ws[f'{col}{row}'].alignment = cell_alignment
            ws[f'{col}{row}'].border = border
        ws[f'A{row}'].font = Font(bold=True)
        
        row += 1
        ws[f'A{row}'] = 'Actual 1'
        ws[f'B{row}'] = cm[1][0]
        ws[f'C{row}'] = cm[1][1]
        for col in ['A', 'B', 'C']:
            ws[f'{col}{row}'].alignment = cell_alignment
            ws[f'{col}{row}'].border = border
        ws[f'A{row}'].font = Font(bold=True)
        
        # Feature Importance
        row += 3
        ws.merge_cells(f'A{row}:B{row}')
        ws[f'A{row}'] = 'FEATURE IMPORTANCE (Top 10)'
        ws[f'A{row}'].font = Font(bold=True, size=12)
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'A{row}'].fill = PatternFill(start_color="385723", end_color="385723", fill_type="solid")
        ws[f'A{row}'].font = Font(bold=True, color="FFFFFF", size=12)
        
        row += 1
        ws[f'A{row}'] = 'Feature'
        ws[f'B{row}'] = 'Importance'
        ws[f'A{row}'].fill = header_fill
        ws[f'B{row}'].fill = header_fill
        ws[f'A{row}'].font = header_font
        ws[f'B{row}'].font = header_font
        ws[f'A{row}'].alignment = cell_alignment
        ws[f'B{row}'].alignment = cell_alignment
        
        row += 1
        for _, feat_row in results['feature_importance'].head(10).iterrows():
            ws[f'A{row}'] = feat_row['feature']
            ws[f'B{row}'] = f"{feat_row['importance']:.4f}"
            ws[f'A{row}'].alignment = cell_alignment
            ws[f'B{row}'].alignment = cell_alignment
            ws[f'A{row}'].border = border
            ws[f'B{row}'].border = border
            row += 1
        
        # Điều chỉnh độ rộng cột
        ws.column_dimensions['A'].width = 25
        ws.column_dimensions['B'].width = 15
        ws.column_dimensions['C'].width = 15
        ws.column_dimensions['D'].width = 15
        
        # Lưu file
        wb.save(filename)
        print(f"✓ Đã xuất metrics ra file: {filename}")
        
        return filename
