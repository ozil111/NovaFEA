
void pre_tiesurfnodeint(int *param_1,int *param_2,undefined8 param_3,int *param_4,longlong param_5,
                       longlong param_6,longlong param_7,longlong param_8,longlong param_9,
                       longlong param_10,longlong param_11,longlong param_12,longlong param_13,
                       longlong param_14,longlong param_15,longlong param_16,longlong param_17,
                       longlong param_18,longlong param_19,longlong param_20)

{
  int iVar1;
  int iVar2;
  int iVar3;
  longlong lVar4;
  longlong lVar5;
  longlong lVar6;
  longlong lVar7;
  longlong lVar8;
  undefined4 local_48 [2];
  
                    /* 0x174d9a0  7517  pre_tiesurfnodeint */
  bcu_hshintifccrt();
  *param_4 = 0;
  lVar5 = 1;
  iVar1 = *param_1;
  if (0 < (longlong)iVar1) {
    do {
      lVar7 = 1;
      lVar6 = (longlong)*(int *)(param_11 + -4 + lVar5 * 4);
      iVar2 = *(int *)(param_5 + -4 + lVar5 * 4);
      lVar4 = (longlong)*(int *)(param_7 + -4 + lVar5 * 4);
      lVar8 = (longlong)*(int *)(param_13 + -4 + lVar5 * 4);
      if (0 < lVar6) {
        do {
          if ((*(int *)(param_17 + lVar8 * 4 + -8 + lVar7 * 4) == 2) &&
             (*(int *)(param_15 + lVar8 * 4 + -8 + lVar7 * 4) == 0)) {
            local_48[0] = *(undefined4 *)(param_19 + lVar8 * 4 + -8 + lVar7 * 4);
            iVar3 = bcu_hshintifclkpitm(param_3,local_48);
            if (iVar3 == 0x7fffffff) {
              *param_4 = *param_4 + 1;
              bcu_hshintifcinsitm(param_3,local_48,param_4);
            }
          }
          lVar7 = lVar7 + 1;
        } while (lVar7 <= lVar6);
      }
      lVar6 = 1;
      if (0 < lVar4) {
        do {
          local_48[0] = *(undefined4 *)(param_9 + (longlong)iVar2 * 4 + -8 + lVar6 * 4);
          iVar3 = bcu_hshintifclkpitm(param_3);
          if (iVar3 == 0x7fffffff) {
            *param_4 = *param_4 + 1;
            bcu_hshintifcinsitm(param_3,local_48,param_4);
          }
          lVar6 = lVar6 + 1;
        } while (lVar6 <= lVar4);
      }
      lVar5 = lVar5 + 1;
    } while (lVar5 <= iVar1);
  }
  iVar1 = *param_2;
  lVar5 = 1;
  if (0 < (longlong)iVar1) {
    do {
      lVar4 = 1;
      lVar7 = (longlong)*(int *)(param_12 + -4 + lVar5 * 4);
      iVar2 = *(int *)(param_6 + -4 + lVar5 * 4);
      lVar8 = (longlong)*(int *)(param_8 + -4 + lVar5 * 4);
      lVar6 = (longlong)*(int *)(param_14 + -4 + lVar5 * 4);
      if (0 < lVar7) {
        do {
          if ((*(int *)(param_18 + lVar6 * 4 + -8 + lVar4 * 4) == 2) &&
             (*(int *)(param_16 + lVar6 * 4 + -8 + lVar4 * 4) == 0)) {
            local_48[0] = *(undefined4 *)(param_20 + lVar6 * 4 + -8 + lVar4 * 4);
            iVar3 = bcu_hshintifclkpitm(param_3,local_48);
            if (iVar3 == 0x7fffffff) {
              *param_4 = *param_4 + 1;
              bcu_hshintifcinsitm(param_3,local_48,param_4);
            }
          }
          lVar4 = lVar4 + 1;
        } while (lVar4 <= lVar7);
      }
      lVar4 = 1;
      if (0 < lVar8) {
        do {
          local_48[0] = *(undefined4 *)(param_10 + (longlong)iVar2 * 4 + -8 + lVar4 * 4);
          iVar3 = bcu_hshintifclkpitm(param_3);
          if (iVar3 == 0x7fffffff) {
            *param_4 = *param_4 + 1;
            bcu_hshintifcinsitm(param_3,local_48,param_4);
          }
          lVar4 = lVar4 + 1;
        } while (lVar4 <= lVar8);
      }
      lVar5 = lVar5 + 1;
    } while (lVar5 <= iVar1);
  }
  return;
}


