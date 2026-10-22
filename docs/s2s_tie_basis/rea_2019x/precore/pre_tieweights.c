
void pre_tieweights(void)

{
  while( true ) {
    if ((DAT_18213fbc8 & 0x9d97ff) == 0x9d97ff) {
      FUN_181752090();
      return;
    }
    if ((DAT_18213fbc8 & 1) != 0) break;
    FUN_181858760();
  }
  FUN_1817524d0();
  return;
}


