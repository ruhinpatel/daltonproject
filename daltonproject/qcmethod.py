class QCMethod:
    """Specifies the QC method including all settings specifying the details of the method for given program. Note that
    the QCMethod class is dynamic, in the sense that we can make a few choices at a top level and expand it deeper down
    in the code to add tailored specifications later on."""
    def __init__(self, qc_method):
        # QC method
        self.qc_method = qc_method.upper()
