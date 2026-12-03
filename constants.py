ECG_PATTERNS_CHINESE = [
    "窦性心律",
    "心律规整",
    "规律不齐",
    "绝对不齐",
    "心动过缓",
    "房性心动过速",
    "室上性心动过速",
    "室性心动过速",
    "房性逸搏心律",
    "交界性心律",
    "室性心律",
    "房性早搏",
    "室性早搏",
    "心房颤动",
    "心房扑动",
    "一度房室传导阻滞",
    "二度I型房室传导阻滞",
    "二度II型房室传导阻滞",
    "三度房室传导阻滞",
    "左束支传导阻滞",
    "右束支传导阻滞",
    "左前分支传导阻滞",
    "左后分支传导阻滞",
    "非特异性室内传导延迟",
    "Delta波",
    "预激综合征(WPW)",
    "心电轴左偏",
    "心电轴右偏",
    "电轴右上偏",
    "左房扩大",
    "右房扩大",
    "双房扩大",
    "左心室肥厚",
    "右心室肥厚",
    "急性心肌梗死",
    "急性心包炎",
    "前壁ST段抬高(V3-V4)",
    "间隔壁ST段抬高(V1-V2)",
    "下壁ST段抬高(II,III,aVF)",
    "侧壁ST段抬高(I,aVL,V5-V6)",
    "后壁ST段抬高(V7-V8-V9)",
    "前壁ST段低压(V3-V4)",
    "间隔壁ST段低压(V1-V2)",
    "下壁ST段低压(II,III,aVF)",
    "侧壁ST段低压(I,avL,V5-V6)",
    "ST段下斜型低压",
    "ST段上斜型低压",
    "前壁T波倒置(V3-V4)",
    "间隔壁T波倒置(V1-V2)",
    "下壁T波倒置(II,III,aVF)",
    "侧壁T波倒置(I,aVL,V5-V6)",
    "前壁Q波(V3-V4)",
    "间隔壁Q波(V1-V2)",
    "下壁Q波(II,III,aVF)",
    "侧壁Q波(I,aVL,V5-V6)",
    "后壁Q波(V7-V9)",
    "心房起搏",
    "心室起搏",
    "左室起搏",
    "单形性",
    "多形性",
    "V1-V2-V3导联QS波",
    "V5-V6导联R波",
    "V1-V2导联rSR'波形",
    "V5-V6-I,aVL导联qRS波形",
    "III导联QRS波负向",
    "V1-V2导联R/S比值>1",
    "SV1+RV5/RV6>35mm",
    "RV1+SV6>11mm",
    "RaVL>11mm",
    "低电压",
    "QT间期延长",
    "U波",
    "早期复极",
    "Brugada波",
    "导联连接错误",
    "无QRS波",
]

ECG_PATTERNS = [
    "Sinusal",
    "Regular",
    "Regularly irregular",
    "Irregularly irregular",
    "Bradycardia",
    "Atrial tachycardia (>= 100 BPM)",
    "Supraventricular tachycardia",
    "Ventricular tachycardia",
    "Ectopic atrial rhythm (< 100 BPM)",
    "Junctional rhythm",
    "Ventricular Rhythm",
    "Premature atrial complex",
    "Premature ventricular complex",
    "Afib",
    "Atrial flutter",
    "1st degree AV block",
    "2nd degree AV block - mobitz 1",
    "2nd degree AV block - mobitz 2",
    "Third Degree AV Block",
    "Left bundle branch block",
    "Right bundle branch block",
    "Left anterior fascicular block",
    "Left posterior fascicular block",
    "Nonspecific intraventricular conduction delay",
    "Delta wave",
    "Wolff-Parkinson-White (Pre-excitation syndrome)",
    "Left axis deviation",
    "Right axis deviation",
    "Right superior axis",
    "Left atrial enlargement",
    "Right atrial enlargement",
    "Bi-atrial enlargement",
    "Left ventricular hypertrophy",
    "Right ventricular hypertrophy",
    "Acute MI",
    "Acute pericarditis",
    "ST elevation (anterior - V3-V4)",
    "ST elevation (septal - V1-V2)",
    "ST elevation (inferior - II, III, aVF)",
    "ST elevation (lateral - I, aVL, V5-V6)",
    "ST elevation (posterior - V7-V8-V9)",
    "ST depression (anterior - V3-V4)",
    "ST depression (septal- V1-V2)",
    "ST depression (inferior - II, III, aVF)",
    "ST depression (lateral - I, avL, V5-V6)",
    "ST downslopping",
    "ST upslopping",
    "T wave inversion (anterior - V3-V4)",
    "T wave inversion (septal- V1-V2)",
    "T wave inversion (inferior - II, III, aVF)",
    "T wave inversion (lateral -I, aVL, V5-V6)",
    "Q wave (anterior - V3-V4)",
    "Q wave (septal- V1-V2)",
    "Q wave (inferior - II, III, aVF)",
    "Q wave (lateral- I, aVL, V5-V6)",
    "Q wave (posterior - V7-V9)",
    "Atrial paced",
    "Ventricular paced",
    "LV pacing",
    "Monomorph",
    "Polymorph",
    "QS complex in V1-V2-V3",
    "R complex in V5-V6",
    "rSR' in V1-V2",
    "qRS in V5-V6-I, aVL",
    "QRS complex negative in III",
    "R/S ratio in V1-V2 >1",
    "SV1 + RV5 or RV6 > 35 mm",
    "RV1 + SV6 > 11 mm",
    "RaVL > 11 mm",
    "Low voltage",
    "Prolonged QT",
    "U wave",
    "Early repolarization",
    "Brugada",
    "Lead misplacement",
    "no_qrs",
]

BERT_THRESHOLDS = {
    "Rhythm Disorders": {
        "macro_threshold": 0.34,
        "micro_threshold": 0.45
    },
    "Conduction Disorder": {
        "macro_threshold": 0.43,
        "micro_threshold": 0.41
    },
    "Enlargement of the heart chambers": {
        "macro_threshold": 0.38,
        "micro_threshold": 0.38
    },
    "Pericarditis": {
        "macro_threshold": 0.38,
        "micro_threshold": 0.38
    },
    "Infarction or ischemia": {
        "macro_threshold": 0.4,
        "micro_threshold": 0.4
    },
    "Other diagnoses": {
        "macro_threshold": 0.52,
        "micro_threshold": 0.56
    },
    "Sinusal": {
        "threshold": 0.43
    },
    "Regular": {
        "threshold": 0.48
    },
    "Regularly irregular": {
        "threshold": 0.58
    },
    "Irregularly irregular": {
        "threshold": 0.58
    },
    "Bradycardia": {
        "threshold": 0.57
    },
    "Atrial tachycardia (>= 100 BPM)": {
        "threshold": 0.39
    },
    "Supraventricular tachycardia": {
        "threshold": 0.42
    },
    "Ventricular tachycardia": {
        "threshold": 0.35
    },
    "Ectopic atrial rhythm (< 100 BPM)": {
        "threshold": 0.4
    },
    "Junctional rhythm": {
        "threshold": 0.43
    },
    "Ventricular Rhythm": {
        "threshold": 0.33
    },
    "Premature atrial complex": {
        "threshold": 0.33
    },
    "Premature ventricular complex": {
        "threshold": 0.34
    },
    "Afib": {
        "threshold": 0.46
    },
    "Atrial flutter": {
        "threshold": 0.44
    },
    "1st degree AV block": {
        "threshold": 0.31
    },
    "2nd degree AV block - mobitz 1": {
        "threshold": 0.51
    },
    "2nd degree AV block - mobitz 2": {
        "threshold": 0.37
    },
    "Third Degree AV Block": {
        "threshold": 0.37
    },
    "Left bundle branch block": {
        "threshold": 0.31
    },
    "Right bundle branch block": {
        "threshold": 0.38
    },
    "Left anterior fascicular block": {
        "threshold": 0.45
    },
    "Left posterior fascicular block": {
        "threshold": 0.35
    },
    "Nonspecific intraventricular conduction delay": {
        "threshold": 0.34
    },
    "Delta wave": {
        "threshold": 0.3
    },
    "Wolff-Parkinson-White (Pre-excitation syndrome)": {
        "threshold": 0.28
    },
    "Left axis deviation": {
        "threshold": 0.46
    },
    "Right axis deviation": {
        "threshold": 0.49
    },
    "Right superior axis": {
        "threshold": 0.43
    },
    "Left atrial enlargement": {
        "threshold": 0.52
    },
    "Right atrial enlargement": {
        "threshold": 0.26
    },
    "Bi-atrial enlargement": {
        "threshold": 0.29
    },
    "Left ventricular hypertrophy": {
        "threshold": 0.38
    },
    "Right ventricular hypertrophy": {
        "threshold": 0.38
    },
    "Acute MI": {
        "threshold": 0.38
    },
    "Acute pericarditis": {
        "threshold": 0.38
    },
    "ST elevation (anterior - V3-V4)": {
        "threshold": 0.46
    },
    "ST elevation (septal - V1-V2)": {
        "threshold": 0.48
    },
    "ST elevation (inferior - II, III, aVF)": {
        "threshold": 0.36
    },
    "ST elevation (lateral - I, aVL, V5-V6)": {
        "threshold": 0.46
    },
    "ST elevation (posterior - V7-V8-V9)": {
        "threshold": 0.4
    },
    "ST depression (anterior - V3-V4)": {
        "threshold": 0.48
    },
    "ST depression (septal- V1-V2)": {
        "threshold": 0.41
    },
    "ST depression (inferior - II, III, aVF)": {
        "threshold": 0.51
    },
    "ST depression (lateral - I, avL, V5-V6)": {
        "threshold": 0.51
    },
    "ST downslopping": {
        "threshold": 0.37
    },
    "ST upslopping": {
        "threshold": 0.39
    },
    "T wave inversion (anterior - V3-V4)": {
        "threshold": 0.58
    },
    "T wave inversion (septal- V1-V2)": {
        "threshold": 0.65
    },
    "T wave inversion (inferior - II, III, aVF)": {
        "threshold": 0.6
    },
    "T wave inversion (lateral -I, aVL, V5-V6)": {
        "threshold": 0.59
    },
    "Q wave (anterior - V3-V4)": {
        "threshold": 0.37
    },
    "Q wave (septal- V1-V2)": {
        "threshold": 0.51
    },
    "Q wave (inferior - II, III, aVF)": {
        "threshold": 0.46
    },
    "Q wave (lateral- I, aVL, V5-V6)": {
        "threshold": 0.51
    },
    "Q wave (posterior - V7-V9)": {
        "threshold": 0.34
    },
    "Atrial paced": {
        "threshold": 0.42
    },
    "Ventricular paced": {
        "threshold": 0.34
    },
    "LV pacing": {
        "threshold": 0.28
    },
    "Monomorph": {
        "threshold": 0.51
    },
    "Polymorph": {
        "threshold": 0.61
    },
    "QS complex in V1-V2-V3": {
        "threshold": 0.57
    },
    "R complex in V5-V6": {
        "threshold": 0.4
    },
    "rSR' in V1-V2": {
        "threshold": 0.56
    },
    "qRS in V5-V6-I, aVL": {
        "threshold": 0.63
    },
    "QRS complex negative in III": {
        "threshold": 0.56
    },
    "R/S ratio in V1-V2 >1": {
        "threshold": 0.52
    },
    "SV1 + RV5 or RV6 > 35 mm": {
        "threshold": 0.48
    },
    "RV1 + SV6 > 11 mm": {
        "threshold": 0.53
    },
    "RaVL > 11 mm": {
        "threshold": 0.65
    },
    "Low voltage": {
        "threshold": 0.5
    },
    "Prolonged QT": {
        "threshold": 0.4
    },
    "U wave": {
        "threshold": 0.26
    },
    "Early repolarization": {
        "threshold": 0.4
    },
    "Brugada": {
        "threshold": 0.22
    },
    "Lead misplacement": {
        "threshold": 0.32
    },
    "no_qrs": {
        "threshold": 0.27
    }
}