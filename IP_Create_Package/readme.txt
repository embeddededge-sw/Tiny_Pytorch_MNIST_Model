

1) cnn_mnist_mm.v is the file which does challenging work of providing same AXI interface as was provided in case of Le-NET 5
and VGG style model. It also writes code to provide same interface - 

 *    s_axi_control   : AP_CTRL (0x00), OUTMODEL0 (0x10)
 *    s_axi_control_r : inmodel pointer (0x10/0x14)
 *    m_axi_gmem1     : AXI4 master to read image from BRAM

2) This IP included weight and bias as part of RTL, as it is just 796 parameters. It is not loaded at run time, as it is done in
case of LeNet-5 and VGG style model.
