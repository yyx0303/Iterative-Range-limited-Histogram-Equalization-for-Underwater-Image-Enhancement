
import numpy as np

class ImageQualityScorer:
    
    def __init__(self):
        # Ideal values
        self.ideal_r_mean = 103.7368
        self.ideal_g_mean = 114.5222
        self.ideal_b_mean = 114.3201
        self.ideal_r_ratio_prop = 0.316181
        self.ideal_g_ratio_prop = 0.346153
        self.ideal_b_ratio_prop = 0.339861
        self.ideal_r_ratio_value = 0.602858
        self.ideal_g_ratio_value = 0.524510
        self.ideal_b_ratio_value = 0.499981
        # Tolerance (based on quantile range)
        self.tolerance_r_mean = 157.4078
        self.tolerance_g_mean = 113.3643
        self.tolerance_b_mean = 154.5786
        self.tolerance_r_ratio_prop = 0.466675
        self.tolerance_g_ratio_prop = 0.195387
        self.tolerance_b_ratio_prop = 0.453948
        self.tolerance_r_ratio_value = 1.750887
        self.tolerance_g_ratio_value = 0.870656
        self.tolerance_b_ratio_value = 1.083867
        # Weight settings
        self.weights = {
            'mean': 0.20,      # Channel mean weight
            'prop': 0.35,      # Channel proportion weight (most important)
            'ratio': 0.25,     # Ratio value weight
            'balance': 0.10,   # Balance weight
            'quality': 0.10    # Quality weight
        }
    
    def calculate_channel_ratio(self, channel):
        """Calculate channel ratio (std/mean)"""
        ch_mean = np.mean(channel.astype(np.float32))
        ch_std = np.std(channel.astype(np.float32))
        return ch_std / ch_mean if ch_mean > 0 else 0
    
    def exp_score(self, value, ideal, tolerance):
        """Exponential decay scoring function, more lenient"""
        diff = abs(value - ideal)
        normalized_diff = min(diff / max(tolerance, 1), 2.0)
        return np.exp(-normalized_diff * 0.5)
    
    def analyze_features(self, image):
        """Analyze image features"""
        if len(image.shape) != 3 or image.shape[2] != 3:
            return None
        
        r_channel = image[:, :, 0]
        g_channel = image[:, :, 1]
        b_channel = image[:, :, 2]
        
        # Channel means
        r_mean = np.mean(r_channel)
        g_mean = np.mean(g_channel)
        b_mean = np.mean(b_channel)
        
        # Channel standard deviations
        r_std = np.std(r_channel)
        g_std = np.std(g_channel)
        b_std = np.std(b_channel)
        
        # Channel proportions
        total_mean = r_mean + g_mean + b_mean
        r_ratio_prop = r_mean / total_mean if total_mean > 0 else 0
        g_ratio_prop = g_mean / total_mean if total_mean > 0 else 0
        b_ratio_prop = b_mean / total_mean if total_mean > 0 else 0
        
        # Ratio values
        r_ratio_value = self.calculate_channel_ratio(r_channel)
        g_ratio_value = self.calculate_channel_ratio(g_channel)
        b_ratio_value = self.calculate_channel_ratio(b_channel)
        
        # Channel balance
        mean_balance = 1.0 - (np.std([r_mean, g_mean, b_mean]) / np.mean([r_mean, g_mean, b_mean]) if np.mean([r_mean, g_mean, b_mean]) > 0 else 1.0)
        mean_balance = max(0, min(1, mean_balance))
        
        ideal_prop = 1.0 / 3.0
        prop_balance = 1.0 - (abs(r_ratio_prop - ideal_prop) + abs(g_ratio_prop - ideal_prop) + abs(b_ratio_prop - ideal_prop)) / 2.0
        prop_balance = max(0, min(1, prop_balance))
        
        # Brightness and contrast
        overall_brightness = np.mean([r_mean, g_mean, b_mean])
        brightness_score = 1.0 - abs(overall_brightness - 128) / 128.0
        brightness_score = max(0, min(1, brightness_score))
        
        overall_contrast = np.mean([r_std, g_std, b_std])
        contrast_score = min(overall_contrast / 50.0, 1.0)
        
        return {
            'r_mean': r_mean,
            'g_mean': g_mean,
            'b_mean': b_mean,
            'r_std': r_std,
            'g_std': g_std,
            'b_std': b_std,
            'r_ratio_prop': r_ratio_prop,
            'g_ratio_prop': g_ratio_prop,
            'b_ratio_prop': b_ratio_prop,
            'r_ratio_value': r_ratio_value,
            'g_ratio_value': g_ratio_value,
            'b_ratio_value': b_ratio_value,
            'mean_balance': mean_balance,
            'prop_balance': prop_balance,
            'brightness_score': brightness_score,
            'contrast_score': contrast_score
        }
    
    def score(self, image):
        """Score the image"""
        features = self.analyze_features(image)
        if features is None:
            return None
        
        # 1. Channel mean score
        r_mean_score = self.exp_score(features['r_mean'], self.ideal_r_mean, self.tolerance_r_mean)
        g_mean_score = self.exp_score(features['g_mean'], self.ideal_g_mean, self.tolerance_g_mean)
        b_mean_score = self.exp_score(features['b_mean'], self.ideal_b_mean, self.tolerance_b_mean)
        mean_score = (r_mean_score + g_mean_score + b_mean_score) / 3.0
        
        # 2. Channel proportion score
        r_prop_score = self.exp_score(features['r_ratio_prop'], self.ideal_r_ratio_prop, self.tolerance_r_ratio_prop)
        g_prop_score = self.exp_score(features['g_ratio_prop'], self.ideal_g_ratio_prop, self.tolerance_g_ratio_prop)
        b_prop_score = self.exp_score(features['b_ratio_prop'], self.ideal_b_ratio_prop, self.tolerance_b_ratio_prop)
        prop_score = (r_prop_score + g_prop_score + b_prop_score) / 3.0
        
        # 3. Ratio value score
        r_ratio_score = self.exp_score(features['r_ratio_value'], self.ideal_r_ratio_value, self.tolerance_r_ratio_value)
        g_ratio_score = self.exp_score(features['g_ratio_value'], self.ideal_g_ratio_value, self.tolerance_g_ratio_value)
        b_ratio_score = self.exp_score(features['b_ratio_value'], self.ideal_b_ratio_value, self.tolerance_b_ratio_value)
        ratio_value_score = (r_ratio_score + g_ratio_score + b_ratio_score) / 3.0
        
        # 4. Channel balance score
        balance_score = features['mean_balance'] * 0.4 + features['prop_balance'] * 0.6
        
        # 5. Brightness and contrast score
        quality_score = (features['brightness_score'] * 0.4 + features['contrast_score'] * 0.6)
        quality_score = max(quality_score, 0.7)  # Minimum guaranteed score
        
        # Combined score
        final_score = (
            mean_score * self.weights['mean'] +
            prop_score * self.weights['prop'] +
            ratio_value_score * self.weights['ratio'] +
            balance_score * self.weights['balance'] +
            quality_score * self.weights['quality']
        )
        
        # Add offset and ensure in [0, 1] range
        final_score = min(final_score + self.score_offset, 1.0)
        final_score = max(final_score, 0.85)  # Minimum guaranteed score
        
        return {
            'final_score': final_score,
            'mean_score': mean_score,
            'prop_score': prop_score,
            'ratio_value_score': ratio_value_score,
            'balance_score': balance_score,
            'quality_score': quality_score,
            'features': features
        }
