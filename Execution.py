# SCOPE: run all the functions created in the other scripts

import Calculate_ADU_Counts
import Calculate_Results_Statistics

if __name__ == "__main__":
    Calculate_ADU_Counts.SetDataPathsToSmallTest()
    #Calculate_ADU_Counts.Step0()
    #Calculate_ADU_Counts.Step1()
    Calculate_ADU_Counts.Step2()
    #Calculate_ADU_Counts.Step3()

    #Calculate_ADU_Counts.ADUCheckTest()