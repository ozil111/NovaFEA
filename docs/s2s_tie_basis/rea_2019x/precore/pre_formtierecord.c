
void pre_formtierecord(int *param_1,undefined8 param_2,int *param_3,undefined8 param_4,int *param_5,
                      undefined8 param_6,undefined8 param_7,int *param_8,int *param_9,int *param_10,
                      int *param_11,undefined8 param_12,longlong param_13,undefined8 param_14,
                      longlong param_15,longlong param_16,undefined8 param_17,undefined8 param_18)

{
  int iVar1;
  int iVar2;
  int iVar3;
  int iVar4;
  undefined8 uVar5;
  undefined8 uVar6;
  undefined8 uVar7;
  longlong lVar8;
  int iVar9;
  
                    /* 0x11e7bd0  6411  pre_formtierecord */
  iVar3 = *param_9;
  iVar4 = *param_11;
  iVar9 = *param_8;
  if (*param_8 < iVar4) {
    iVar9 = iVar4;
  }
  iVar2 = iVar3 * 4 + *param_10 * 5 + 1;
  iVar1 = iVar3 + iVar2;
  iVar9 = ((*param_5 + 1) - (*param_5 + 1 >> 0x1f) >> 1) + 1 + iVar9;
  lVar8 = (longlong)(*param_3 + iVar9);
  uVar5 = adb_globalmemopeni(param_11);
  uVar6 = adb_globalmemopeni(param_11);
  uVar7 = adb_globalmemopeni();
  pre_counttierecords(param_9,param_2,param_4,param_12,param_13 + -4 + (longlong)iVar1 * 4,
                      param_13 + -4 + (longlong)(iVar3 + iVar1) * 4,
                      param_13 + -4 + (longlong)iVar2 * 4,param_15 + -8 + (longlong)iVar9 * 8,
                      param_15 + -8 + lVar8 * 8,param_15 + -8 + ((longlong)iVar4 + 1 + lVar8) * 8,
                      param_16 + -8 + (longlong)*param_1 * 8,param_14,param_17,param_18);
  adb_memclose(uVar5);
  adb_memclose(uVar6);
  adb_memclose(uVar7);
  return;
}


