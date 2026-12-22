#Principal columns name, to change if the name change in the inputcsv file
TIMESTAMP_COL = "timestamp"

STATE_COL = "executive_tlm_current_state_id"

CPU_TEMP_COL = "display_ssc_tlm_1_pixel_cpu_temp"
GPU_TEMP_COL = "display_ssc_tlm_1_pixel_gpu_temp"
DISPLAY_TEMP_COL = "display_ssc_tlm_1_pixel_display_temp"

CPU_USAGE_COL = "display_ssc_tlm_1_pixel_cpu_usage"

CURRENT_4V_COL = "display_ssc_tlm_1_current_4v"
CURRENT_5V_COL = "display_ssc_tlm_1_current_5v"

ADC_TEMP_COLS = [
    "lcm_ssc_tlm_0_adc_therm_14",
    "lcm_ssc_tlm_0_adc_therm_15"
]
ADC_14_COL="lcm_ssc_tlm_0_adc_therm_14"
ADC_15_COL="lcm_ssc_tlm_0_adc_therm_15"

GNC_COLS = [
    "gnc_tlm_out.state_machine.gnc_state",
    "gnc_tlm_out.guidance.gnc_submode"
]

SNAPSHOT_COL = "acquisition_manager_tlm_snapshots_taken"

MEM_AVAILABLE_COL="display_ssc_tlm_1_pixel_mem_available"
MEM_TOT_COL="display_ssc_tlm_1_pixel_mem_total"

#name of the column that can be transformed into categorical value cause they can assume only same few values overall
CATEGORICAL_COL=[
    "gnc_submode_mode",
    "gnc_state_mode",
    "executive_tlm_current_state_id"

]

#list of feature that will be used to create the aggregate cycles file with aggregate features such as min,max,median, for each cycle
FEATURE_TO_AGGREGATE=[
    CPU_TEMP_COL,
    CPU_USAGE_COL,
    ADC_15_COL,
    SNAPSHOT_COL,
    CURRENT_4V_COL,
    CURRENT_5V_COL,
    MEM_AVAILABLE_COL
]

#REDUNDANT COLUMNS cause only display_ssc_tlm_1_pixel_cpu_temp_missing and cpu_temp and adc_15 is enough, display_ssc_tlm_1_pixel_mem_available_missing is always constant
#IMPORTANT if some variables name is changed rembember also to change the name of redundant columns
REDUNDANT_COLUMNS=[
    "display_ssc_tlm_1_pixel_gpu_temp_missing",#has same information of  cpu_temp_missing
    "display_ssc_tlm_1_current_4v_missing",#has same information of cpu_usage_missing
    "display_ssc_tlm_1_current_5v_missing",#has same information of cpu_usage_missing
    "lcm_ssc_tlm_0_adc_therm_14_missing",#has same information of adc_15_missing
    GPU_TEMP_COL,#has same information of CPU_TEMP_COL
    "display_ssc_tlm_1_pixel_mem_available_missing",#is constant
    "gnc_tlm_out.state_machine.gnc_state_missing"#has same information of gnc_tlm_out.guidance.gnc_submode_missing
]

REDUNDANT_AGGREGATION=[
    "acquisition_manager_tlm_snapshots_taken_min", #is costant
    "cycle_id", "start_time","end_time" #not needed for training and inference
]



#The following definition are not used for the objective of anomaly classification, nevertheless can be used for studying aomaly or training with other objective
#they referes to scripts in Old_files folder

#Columns needed if we want to run the scripts that compute the anomaly for each cycle trought unsupervised anomaly algorithms (in Old_files folder for Anomaly_detection)
FEATURE_COLUMNS_ANOMALY = [
    CPU_TEMP_COL,
    GPU_TEMP_COL,
    DISPLAY_TEMP_COL,
    CPU_USAGE_COL,
    ADC_14_COL,
    ADC_15_COL,
    SNAPSHOT_COL,
    CURRENT_4V_COL,
    CURRENT_5V_COL,
    MEM_AVAILABLE_COL
]

#columns needed if we use the training for the regression objective of predicting "hours_to_next_anomaly" (in Old_files folder with the tried pipelines for this target)
TARGET_COL="hours_to_next_anomaly"
ANOMALY_LABEL="anomaly_label"
DELTA_T="delta_t"








