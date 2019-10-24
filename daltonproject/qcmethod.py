class QCMethod:
    """Specifies the QC method including all settings specifying the details of the method for given program. Note that
    the QCMethod class is dynamic, in the sense that we can make a few choices at a top level and expand it deeper down
    in the code to add tailored specifications later on."""
    def __init__(self, qc_method=None):
        self.qc_method = {}
        if qc_method is not None:
            if type(qc_method) != str:
                raise TypeError('QC method must be given as a string')
            self.qc_method.update({'qc_method': qc_method.upper()})

    def qc_method(self, qc_method):
        self.qc_method.update({'qc_method': qc_method.upper()})

